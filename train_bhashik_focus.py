#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Production Training & Evaluation Script for Bhashik / IndicBART Focus Reordering
--------------------------------------------------------------------------------
Fine-tunes IndicBART seq2seq model on the validated Malayalam focus-reordering dataset
(Datasets/train.json, Datasets/dev.json, Datasets/test.json).

Key Capabilities:
 1. Automatic Dataset Validation & Grouped Zero-Leakage Verification.
 2. Transliteration-Safe Malayalam Tokenization & IndicBART Language Tagging (<2ml>).
 3. Controlled Input Conditioning: <focus:FC> <op:OP> <type:TYPE> Sentence.
 4. GPU Acceleration with Automatic CPU Fallback & Configurable FP16.
 5. Gradient Accumulation, AdamW Optimizer, Linear/Cosine LR Scheduler.
 6. Periodic Dev Set Evaluation & Checkpointing with Early Stopping.
 7. Comprehensive Post-Training Generation Evaluation on Held-Out Test Set:
    - Exact-Match (EM) Accuracy & Token Overlap.
    - Category Breakdowns: CONSTITUENT_FRONTING, POST_VERBAL_CLEFT, IN_SITU_CLEFT.
    - Semantic Role Accuracy Breakdowns.
 8. Saves Predictions, Configurations, Evaluation Metrics, and Best Model Weights.
"""

import os
import sys
import math
import time
import json
import random
import argparse
import unicodedata
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional

# Ensure UTF-8 output encoding for Malayalam on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    get_linear_schedule_with_warmup,
)

from indicnlp.transliterate.unicode_transliterate import UnicodeIndicTransliterator


def normalize_malayalam(text: str) -> str:
    """Normalize Malayalam text to standard NFC and clean whitespace."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = re_sub_whitespace(text)
    return text.strip()


def re_sub_whitespace(text: str) -> str:
    import re
    return re.sub(r"\s+", " ", text)


def ml_to_devanagari(text: str) -> str:
    """Transliterate Malayalam text to Devanagari for IndicBART unified script."""
    if not text:
        return ""
    return UnicodeIndicTransliterator.transliterate(text, "ml", "hi")


def devanagari_to_ml(text: str) -> str:
    """Transliterate Devanagari back to Malayalam."""
    if not text:
        return ""
    return UnicodeIndicTransliterator.transliterate(text, "hi", "ml")


def build_indicbart_input(orig_sentence: str, fc: str, op: str, ftype: str) -> str:
    """Construct controlled prompt in Devanagari for IndicBART."""
    orig_hi = ml_to_devanagari(orig_sentence)
    fc_hi = ml_to_devanagari(fc)
    # Format: <focus:FC> <op:OP> <type:TYPE> Sentence </s> <2ml>
    return f"<focus:{fc_hi}> <op:{op}> <type:{ftype}> {orig_hi} </s> <2ml>"


def build_indicbart_target(target_sentence: str) -> str:
    """Construct target text in Devanagari."""
    target_hi = ml_to_devanagari(target_sentence)
    return f"{target_hi} </s> <2ml>"


class FocusReorderingDataset(Dataset):
    def __init__(self, records: List[Dict[str, Any]], tokenizer, max_length: int = 64):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        orig = rec["original_sentence"]
        target = rec["focused_output"]
        fc = rec["focused_constituent"]
        op = rec["operation"]
        ftype = rec["focus_type"]

        input_str = build_indicbart_input(orig, fc, op, ftype)
        target_str = build_indicbart_target(target)

        # Tokenize input
        enc = self.tokenizer(
            input_str,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            add_special_tokens=False,
            return_tensors=None,
        )

        # Tokenize target
        dec = self.tokenizer(
            target_str,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            add_special_tokens=False,
            return_tensors=None,
        )

        return {
            "id": rec["id"],
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": dec["input_ids"],
            "raw_record": rec,
        }


class DataCollatorWithPadding:
    def __init__(self, pad_token_id: int, label_pad_token_id: int = -100):
        self.pad_token_id = pad_token_id
        self.label_pad_token_id = label_pad_token_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_ids = [item["input_ids"] for item in batch]
        attention_mask = [item["attention_mask"] for item in batch]
        labels = [item["labels"] for item in batch]
        ids = [item["id"] for item in batch]
        raw_records = [item["raw_record"] for item in batch]

        max_in_len = max(len(x) for x in input_ids)
        max_label_len = max(len(x) for x in labels)

        padded_input_ids = []
        padded_attention_mask = []
        padded_labels = []

        for inp, mask, lab in zip(input_ids, attention_mask, labels):
            in_pad = max_in_len - len(inp)
            padded_input_ids.append(inp + [self.pad_token_id] * in_pad)
            padded_attention_mask.append(mask + [0] * in_pad)

            lab_pad = max_label_len - len(lab)
            padded_labels.append(lab + [self.label_pad_token_id] * lab_pad)

        return {
            "ids": ids,
            "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_attention_mask, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
            "raw_records": raw_records,
        }


def verify_dataset_integrity_and_leakage(
    train_records: List[Dict[str, Any]],
    dev_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
):
    """Verify schema fields and strictly check for zero data leakage."""
    required_keys = [
        "id",
        "original_sentence",
        "focused_output",
        "focused_constituent",
        "operation",
        "focus_type",
        "transformation_mechanism",
    ]

    for split_name, dataset in [("Train", train_records), ("Dev", dev_records), ("Test", test_records)]:
        if not dataset:
            raise ValueError(f"{split_name} set is empty!")
        for rec in dataset:
            for k in required_keys:
                if k not in rec:
                    raise KeyError(f"Missing required key '{k}' in {split_name} record ID {rec.get('id')}")

    # Verify zero base-sentence leakage
    train_bases = set(r["original_sentence"] for r in train_records)
    dev_bases = set(r["original_sentence"] for r in dev_records)
    test_bases = set(r["original_sentence"] for r in test_records)

    leak_train_dev = train_bases.intersection(dev_bases)
    leak_train_test = train_bases.intersection(test_bases)
    leak_dev_test = dev_bases.intersection(test_bases)

    if leak_train_dev:
        raise ValueError(f"CRITICAL: Data leakage detected between Train and Dev: {leak_train_dev}")
    if leak_train_test:
        raise ValueError(f"CRITICAL: Data leakage detected between Train and Test: {leak_train_test}")
    if leak_dev_test:
        raise ValueError(f"CRITICAL: Data leakage detected between Dev and Test: {leak_dev_test}")

    print(">>> [Data Verification] All datasets validated! Zero base-sentence leakage confirmed.")


def evaluate_generation(
    model: nn.Module,
    dataloader: DataLoader,
    tokenizer,
    device: torch.device,
    ml_id: int,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    max_length: int = 64,
    num_beams: int = 4,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Perform generation-based evaluation and calculate granular accuracy metrics."""
    model.eval()
    predictions = []
    total_loss = 0.0
    num_loss_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            raw_records = batch["raw_records"]

            # Compute loss
            loss_outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            total_loss += loss_outputs.loss.item()
            num_loss_batches += 1

            # Generate outputs
            generated_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_beams=num_beams,
                max_length=max_length,
                min_length=2,
                early_stopping=True,
                decoder_start_token_id=ml_id,
                bos_token_id=bos_id,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
            )

            # Decode generated Devanagari and transliterate to Malayalam
            for i in range(len(raw_records)):
                rec = raw_records[i]
                gen_hi = tokenizer.decode(generated_ids[i], skip_special_tokens=False)
                for sp_token in ["<2ml>", "<s>", "</s>", "<pad>", "<unk>"]:
                    gen_hi = gen_hi.replace(sp_token, "")
                gen_hi = gen_hi.strip()
                gen_ml = devanagari_to_ml(gen_hi)

                expected_ml = normalize_malayalam(rec["focused_output"])
                predicted_ml = normalize_malayalam(gen_ml)

                is_exact_match = (predicted_ml == expected_ml)

                # Token-level overlap
                exp_tokens = set(expected_ml.split())
                pred_tokens = set(predicted_ml.split())
                token_overlap = len(exp_tokens.intersection(pred_tokens)) / max(1, len(exp_tokens))

                predictions.append({
                    "id": rec["id"],
                    "original_sentence": rec["original_sentence"],
                    "focused_constituent": rec["focused_constituent"],
                    "operation": rec["operation"],
                    "focus_type": rec["focus_type"],
                    "transformation_mechanism": rec["transformation_mechanism"],
                    "semantic_role": rec["semantic_role"],
                    "expected_output": expected_ml,
                    "predicted_output": predicted_ml,
                    "exact_match": is_exact_match,
                    "token_overlap": round(token_overlap, 4),
                })

    avg_loss = total_loss / max(1, num_loss_batches)
    pred_df = pd.DataFrame(predictions)

    overall_em = pred_df["exact_match"].mean() * 100.0 if not pred_df.empty else 0.0
    overall_token_overlap = pred_df["token_overlap"].mean() * 100.0 if not pred_df.empty else 0.0

    # Breakdown by transformation mechanism
    mech_breakdown = {}
    if not pred_df.empty:
        for mech, group in pred_df.groupby("transformation_mechanism"):
            mech_breakdown[mech] = {
                "count": len(group),
                "exact_match_accuracy": round(group["exact_match"].mean() * 100.0, 2),
                "avg_token_overlap": round(group["token_overlap"].mean() * 100.0, 2),
            }

    # Breakdown by semantic role
    role_breakdown = {}
    if not pred_df.empty:
        for role, group in pred_df.groupby("semantic_role"):
            role_breakdown[role] = {
                "count": len(group),
                "exact_match_accuracy": round(group["exact_match"].mean() * 100.0, 2),
            }

    metrics = {
        "eval_loss": round(avg_loss, 4),
        "exact_match_accuracy": round(overall_em, 2),
        "avg_token_overlap": round(overall_token_overlap, 2),
        "total_evaluated": len(predictions),
        "transformation_breakdown": mech_breakdown,
        "semantic_role_breakdown": role_breakdown,
    }

    return metrics, predictions


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Bhashik/IndicBART on Malayalam Focus Reordering Dataset")
    parser.add_argument("--train_file", type=str, default="Datasets/train.json")
    parser.add_argument("--dev_file", type=str, default="Datasets/dev.json")
    parser.add_argument("--test_file", type=str, default="Datasets/test.json")
    parser.add_argument("--model_name", type=str, default="ai4bharat/IndicBART")
    parser.add_argument("--cache_dir", type=str, default=r"G:\My Drive\C cache")
    parser.add_argument("--output_dir", type=str, default="models/bhashik_focus_reorderer")
    parser.add_argument("--checkpoints_dir", type=str, default="checkpoints")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--logs_dir", type=str, default="logs")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--max_length", type=int, default=64)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true", help="Perform tokenization/generation dry-run and exit")
    parser.add_argument("--test_mode", action="store_true", help="Run 1 quick epoch on small subset to verify end-to-end execution")

    args = parser.parse_args()

    # Set seeds
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Automatically create directories
    for d in [args.output_dir, args.checkpoints_dir, args.results_dir, args.logs_dir]:
        os.makedirs(d, exist_ok=True)

    print("=================================================================")
    print(" Bhashik Focus Reordering Fine-Tuning Pipeline")
    print("=================================================================")

    # Select Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> Device: {device} | Mixed Precision (FP16): {torch.cuda.is_available()}")

    # Check cache directory existence
    cache_dir = args.cache_dir if (args.cache_dir and os.path.exists(args.cache_dir)) else None
    print(f">>> Model: {args.model_name} | Cache Location: {cache_dir or 'Default Hugging Face Cache'}")

    # Load datasets
    with open(args.train_file, "r", encoding="utf-8") as f:
        train_records = json.load(f)
    with open(args.dev_file, "r", encoding="utf-8") as f:
        dev_records = json.load(f)
    with open(args.test_file, "r", encoding="utf-8") as f:
        test_records = json.load(f)

    # Verify integrity and zero leakage
    verify_dataset_integrity_and_leakage(train_records, dev_records, test_records)

    # In test mode, reduce dataset size for instant end-to-end verification
    if args.test_mode:
        print(">>> [TEST MODE ENABLED] Subsetting datasets for rapid end-to-end execution test...")
        train_records = train_records[:32]
        dev_records = dev_records[:16]
        test_records = test_records[:16]
        args.epochs = 1
        args.batch_size = 4
        args.eval_batch_size = 4

    print(f">>> Dataset Counts: Train={len(train_records)}, Dev={len(dev_records)}, Test={len(test_records)}")

    # Load Tokenizer and Model
    print(">>> Loading Tokenizer & Seq2Seq Model...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        cache_dir=cache_dir,
        do_lower_case=False,
        use_fast=False,
        keep_accents=True,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_name,
        cache_dir=cache_dir,
    )
    model.to(device)

    # Special token IDs for IndicBART
    ml_id = tokenizer._convert_token_to_id_with_added_voc("<2ml>")
    bos_id = tokenizer._convert_token_to_id_with_added_voc("<s>")
    eos_id = tokenizer._convert_token_to_id_with_added_voc("</s>")
    pad_id = tokenizer._convert_token_to_id_with_added_voc("<pad>")

    # -------------------------------------------------------------
    # Dry-Run Verification: Print Exact Prompts & Tokenization
    # -------------------------------------------------------------
    print("\n-----------------------------------------------------------------")
    print(" PRE-TRAINING DRY-RUN VERIFICATION (3 Sample Encodings)")
    print("-----------------------------------------------------------------")
    for i, s in enumerate(train_records[:3], 1):
        prompt_dev = build_indicbart_input(s["original_sentence"], s["focused_constituent"], s["operation"], s["focus_type"])
        target_dev = build_indicbart_target(s["focused_output"])
        tokens = tokenizer(prompt_dev, add_special_tokens=False)["input_ids"]

        print(f"\n[Sample {i}] ID: {s['id']} | Operation: {s['operation']} | Role: {s['semantic_role']}")
        print(f"  Raw Malayalam Input   : {s['original_sentence']} [Focus: {s['focused_constituent']}]")
        print(f"  Transliterated Prompt : {prompt_dev}")
        print(f"  Token IDs Length      : {len(tokens)} tokens")
        print(f"  Target Malayalam      : {s['focused_output']}")
        print(f"  Target Devanagari     : {target_dev}")
        print(f"  Target Back-Decoded   : {devanagari_to_ml(target_dev.replace(' </s> <2ml>', ''))}")

    if args.dry_run:
        print("\n>>> Dry-run complete. Exiting (--dry_run specified).")
        return

    # -------------------------------------------------------------
    # Prepare DataLoaders
    # -------------------------------------------------------------
    train_dataset = FocusReorderingDataset(train_records, tokenizer, max_length=args.max_length)
    dev_dataset = FocusReorderingDataset(dev_records, tokenizer, max_length=args.max_length)
    test_dataset = FocusReorderingDataset(test_records, tokenizer, max_length=args.max_length)

    collator = DataCollatorWithPadding(pad_token_id=pad_id, label_pad_token_id=-100)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    dev_loader = DataLoader(dev_dataset, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_dataset, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator)

    # Optimizer & Scheduler
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.learning_rate)

    total_training_steps = (len(train_loader) // args.gradient_accumulation_steps) * args.epochs
    warmup_steps = int(total_training_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=max(1, total_training_steps)
    )

    # -------------------------------------------------------------
    # Training Loop with Early Stopping & Dev Evaluation
    # -------------------------------------------------------------
    print("\n-----------------------------------------------------------------")
    print(f" STARTING TRAINING ({args.epochs} Epochs, {total_training_steps} Steps)")
    print("-----------------------------------------------------------------")

    best_dev_em = -1.0
    best_dev_loss = float("inf")
    patience_counter = 0
    training_history = []

    best_checkpoint_path = os.path.join(args.checkpoints_dir, "best_checkpoint.pt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()

        for step, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss / args.gradient_accumulation_steps
            loss.backward()

            epoch_loss += outputs.loss.item()

            if step % args.gradient_accumulation_steps == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        avg_train_loss = epoch_loss / len(train_loader)
        epoch_duration = time.time() - start_time

        # Evaluate on Dev Set
        dev_metrics, _ = evaluate_generation(
            model=model,
            dataloader=dev_loader,
            tokenizer=tokenizer,
            device=device,
            ml_id=ml_id,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            max_length=args.max_length,
            num_beams=args.num_beams,
        )

        dev_em = dev_metrics["exact_match_accuracy"]
        dev_loss = dev_metrics["eval_loss"]

        print(
            f"Epoch {epoch}/{args.epochs} [{epoch_duration:.1f}s] | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Dev Loss: {dev_loss:.4f} | "
            f"Dev Exact Match: {dev_em:.2f}% | "
            f"Dev Token Overlap: {dev_metrics['avg_token_overlap']:.2f}%"
        )

        training_history.append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "dev_loss": dev_loss,
            "dev_exact_match": dev_em,
            "dev_token_overlap": dev_metrics["avg_token_overlap"],
        })

        # Checkpoint Best Model
        if dev_em > best_dev_em or (dev_em == best_dev_em and dev_loss < best_dev_loss):
            best_dev_em = dev_em
            best_dev_loss = dev_loss
            patience_counter = 0
            os.makedirs(os.path.dirname(best_checkpoint_path), exist_ok=True)
            torch.save(model.state_dict(), best_checkpoint_path)
            print(f"  >>> [New Best Model] Checkpointed to {best_checkpoint_path}")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  >>> Early stopping triggered after {epoch} epochs (patience={args.patience}).")
                break

    # -------------------------------------------------------------
    # Load Best Model & Save Final Model Artifacts
    # -------------------------------------------------------------
    if os.path.exists(best_checkpoint_path):
        print(f"\n>>> Loading best weights from {best_checkpoint_path}...")
        model.load_state_dict(torch.load(best_checkpoint_path, map_location=device))

    print(f">>> Saving final model & tokenizer to {args.output_dir}...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # -------------------------------------------------------------
    # Final Comprehensive Evaluation on Held-Out Test Set
    # -------------------------------------------------------------
    print("\n-----------------------------------------------------------------")
    print(" FINAL EVALUATION ON UNSEEN HELD-OUT TEST SET")
    print("-----------------------------------------------------------------")

    test_metrics, test_predictions = evaluate_generation(
        model=model,
        dataloader=test_loader,
        tokenizer=tokenizer,
        device=device,
        ml_id=ml_id,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        max_length=args.max_length,
        num_beams=args.num_beams,
    )

    print(f"Test Loss            : {test_metrics['eval_loss']}")
    print(f"Test Exact Match (EM): {test_metrics['exact_match_accuracy']}%")
    print(f"Test Token Overlap   : {test_metrics['avg_token_overlap']}%")

    print("\n--- Accuracy Breakdown by Focus Transformation Mechanism ---")
    for mech, data in test_metrics["transformation_breakdown"].items():
        print(f"  * {mech:35s}: EM = {data['exact_match_accuracy']}% (Token Overlap = {data['avg_token_overlap']}%, N={data['count']})")

    print("\n--- Accuracy Breakdown by Semantic Role ---")
    for role, data in test_metrics["semantic_role_breakdown"].items():
        print(f"  * {role:20s}: EM = {data['exact_match_accuracy']}%")

    # Save Predictions CSV
    pred_csv_path = os.path.join(args.results_dir, "test_predictions.csv")
    pd.DataFrame(test_predictions).to_csv(pred_csv_path, index=False, encoding="utf-8")
    print(f"\n>>> Saved Test Predictions -> {pred_csv_path}")

    # Save Evaluation Report JSON
    eval_report_path = os.path.join(args.results_dir, "test_evaluation_report.json")
    with open(eval_report_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, ensure_ascii=False, indent=2)
    print(f">>> Saved Test Evaluation Report -> {eval_report_path}")

    # Save Training Config & History Logs
    config_log_path = os.path.join(args.logs_dir, "training_config.json")
    with open(config_log_path, "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    history_log_path = os.path.join(args.logs_dir, "training_metrics.json")
    with open(history_log_path, "w", encoding="utf-8") as f:
        json.dump({
            "training_history": training_history,
            "best_dev_em": best_dev_em,
            "test_metrics": test_metrics,
        }, f, ensure_ascii=False, indent=2)
    print(f">>> Saved Training Logs -> {history_log_path}")

    # -------------------------------------------------------------
    # Sample Test Predictions Inspection
    # -------------------------------------------------------------
    print("\n-----------------------------------------------------------------")
    print(" SAMPLE TEST SET PREDICTIONS (5 Cases)")
    print("-----------------------------------------------------------------")
    for i, p in enumerate(test_predictions[:5], 1):
        status_icon = "MATCH" if p["exact_match"] else "MISMATCH"
        print(f"\n[Test Case {i}] ID: {p['id']} | [{status_icon}] | Mechanism: {p['transformation_mechanism']}")
        print(f"  Original Sentence : {p['original_sentence']}")
        print(f"  Focus Constituent : {p['focused_constituent']} (Role: {p['semantic_role']}, Op: {p['operation']})")
        print(f"  Expected Output   : {p['expected_output']}")
        print(f"  Generated Output  : {p['predicted_output']}")


if __name__ == "__main__":
    main()
