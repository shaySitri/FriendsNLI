from datasets import load_dataset, Dataset, DatasetDict
from sklearn.metrics import classification_report, confusion_matrix
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, )
import numpy as np
import os
import pandas as pd
from sklearn.model_selection import train_test_split

# disable wandb service
os.environ["WANDB_DISABLED"] = "true"


class GeneralNLITrainer:
    def __init__(
            self,
            model_checkpoint,
            num_labels=3,
            max_length=128,
            batch_size=16,
            epochs=3,
            output_dir=None,
            logging_dir=None,
            device=None,  # If you want to support device selection (optional)
    ):
        self.model_checkpoint = model_checkpoint
        self.num_labels = num_labels
        self.max_length = max_length
        self.batch_size = batch_size
        self.epochs = epochs
        self.output_dir = output_dir or f"./{model_checkpoint.replace('/', '_')}_nli_output"
        self.logging_dir = logging_dir or f"./{model_checkpoint.replace('/', '_')}_nli_logs"
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_checkpoint, num_labels=num_labels
        )
        self.trainer = None
        self.dataset = None
        self.encoded_dataset = None

    def load_dataset(self, dataset_name, **kwargs):
        print(f"Loading dataset: {dataset_name}")
        self.dataset = load_dataset(dataset_name, **kwargs)
        return self.dataset

    def tokenize_dataset(self, premise_field="premise", hypothesis_field="hypothesis"):
        assert self.dataset is not None, "You must load a dataset first!"

        def tokenize_function(example):
            return self.tokenizer(
                example[premise_field],
                example[hypothesis_field],
                truncation=True,
                max_length=self.max_length,
                padding="max_length"
            )

        print("Tokenizing dataset...")
        self.encoded_dataset = self.dataset.map(tokenize_function, batched=True)
        columns_to_keep = ["input_ids", "attention_mask", "label"]

        # Add token_type_ids only if present (e.g., for BERT)
        for split in self.encoded_dataset:
            if "token_type_ids" in self.encoded_dataset[split].features:
                columns_to_keep.append("token_type_ids")
            self.encoded_dataset[split].set_format(type="torch", columns=columns_to_keep)
        return self.encoded_dataset

    def set_trainer(self, train_split, eval_split):
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            save_strategy="steps",
            save_steps=5000,
            num_train_epochs=self.epochs,
            learning_rate=2e-5,
            warmup_steps=500,
            weight_decay=0.01,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size * 2,
            save_total_limit=1,
            load_best_model_at_end=True,
            logging_dir=self.logging_dir,
            logging_steps=1000,
            report_to="none",
            evaluation_strategy="steps",
            eval_steps=5000,
        )

        print("Setting up Trainer...")
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.encoded_dataset[train_split],
            eval_dataset=self.encoded_dataset[eval_split],
            tokenizer=self.tokenizer,
        )

        return self.trainer

    def train(self):
        assert self.trainer is not None, "Trainer not set. Call set_trainer() first."
        print("Starting training...")
        self.trainer.train()
        self.trainer.save_model(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)
        print(f"Model/tokenizer saved to: {self.output_dir}")

    def evaluate(self, eval_split):
        assert self.trainer is not None, "Trainer not set. Call set_trainer() first."
        print(f"Evaluating on split: {eval_split}")
        results = self.trainer.evaluate(self.encoded_dataset[eval_split])
        print("Evaluation results:", results)
        return results

    def test(self, test_split):
        assert self.trainer is not None, "Trainer not set. Call set_trainer() first."
        print(f"Testing on split: {test_split}")
        predictions = self.trainer.predict(self.encoded_dataset[test_split])
        preds = np.argmax(predictions.predictions, axis=1)
        labels = predictions.label_ids
        report = classification_report(
            labels, preds, target_names=["entailment", "neutral", "contradiction"]
        )
        matrix = confusion_matrix(labels, preds)
        print("\nClassification Report:\n", report)
        print("\nConfusion Matrix:\n", matrix)
        return {"preds": preds, "labels": labels, "report": report, "matrix": matrix}

    def predict_pairs(self, sentence1, sentence2):
        # For single prediction or batch of pairs
        inputs = self.tokenizer(sentence1, sentence2, return_tensors="pt", padding=True, truncation=True,
                                max_length=self.max_length)
        outputs = self.model(**inputs)
        logits = outputs.logits.detach().cpu().numpy()
        pred = np.argmax(logits, axis=-1)
        label_map = {0: "entailment", 1: "neutral", 2: "contradiction"}
        preds_labels = [label_map[x] for x in pred]
        return preds_labels

    def impress_eval(
            self, jsonl_path,
            sentence1_field="sentence1",
            sentence2_field="sentence2",
            gold_label_field="gold_label",
            max_length=128,
            label2id=None,
            target_names=None,
    ):
        """
        Evaluate the model on a custom IMPRESS/IMPPRESsive JSONL NLI evaluation set.
        :param jsonl_path: Path to JSONL file
        :param sentence1_field: Field name for the first sentence (default "sentence1")
        :param sentence2_field: Field name for the second sentence (default "sentence2")
        :param gold_label_field: Field with gold labels (default "gold_label")
        :param max_length: Max tokenization length
        :param label2id: Dict mapping gold labels to integers
        :param target_names: List of string label names (for report)
        """
        print(f"Loading evaluation set from {jsonl_path}")

        label2id = label2id or {"entailment": 0, "neutral": 1, "contradiction": 2}
        id2label = {v: k for k, v in label2id.items()}
        target_names = target_names or ["entailment", "neutral", "contradiction"]

        # 1. Load the JSONL dataset
        test_dataset = load_dataset("json", data_files=jsonl_path)["train"]

        # 2. Map gold labels to ids
        def map_labels(example):
            example["label"] = label2id[example[gold_label_field]]
            return example

        test_dataset = test_dataset.map(map_labels)

        # 3. Tokenize sentence pairs
        def tokenize_function(example):
            return self.tokenizer(
                example[sentence1_field],
                example[sentence2_field],
                truncation=True,
                max_length=max_length,
                padding="max_length"
            )

        test_dataset = test_dataset.map(tokenize_function, batched=True)

        # 4. Format as PyTorch tensors
        columns_to_keep = ["input_ids", "attention_mask", "label"]
        if "token_type_ids" in test_dataset.features:
            columns_to_keep.append("token_type_ids")
        test_dataset.set_format(type="torch", columns=columns_to_keep)

        # 5. Run evaluation
        print("Running evaluation on IMPRESS set...")
        results = self.trainer.evaluate(eval_dataset=test_dataset)
        print("Evaluation results:", results)

        # 6. Get predictions and print metrics
        predictions = self.trainer.predict(test_dataset)
        preds = np.argmax(predictions.predictions, axis=1)
        labels = predictions.label_ids

        print("\nClassification Report:\n")
        print(classification_report(labels, preds, target_names=target_names))
        print("\nConfusion Matrix:")
        print(confusion_matrix(labels, preds))

        return {
            "results": results,
            "preds": preds,
            "labels": labels,
            "classification_report": classification_report(labels, preds, target_names=target_names, output_dict=True),
            "confusion_matrix": confusion_matrix(labels, preds),
        }

    def evaluate_impress_presuppositions(self):
        presuppositions_tests = {
            "all_n": "./outputs/IMPPRES/presupposition/all_n_presupposition.jsonl",
            "both": "./outputs/IMPPRES/presupposition/both_presupposition.jsonl",
            "change_of_state": "./outputs/IMPPRES/presupposition/change_of_state.jsonl",
            "cleft_existence": "./outputs/IMPPRES/presupposition/cleft_existence.jsonl",
            "cleft_uniqueness": "./outputs/IMPPRES/presupposition/cleft_uniqueness.jsonl",
            "only": "./outputs/IMPPRES/presupposition/only_presupposition.jsonl",
            "possessed_definites_existence": "./outputs/IMPPRES/presupposition/possessed_definites_existence.jsonl",
            "possessed_definites_uniqueness": "./outputs/IMPPRES/presupposition/possessed_definites_uniqueness.jsonl",
            "question": "./outputs/IMPPRES/presupposition/question_presupposition.jsonl",
        }
        for presupposition_test_name, presupposition_test_path in presuppositions_tests.items():
            print(f"Evaluating IMPRESS presupposition test: {presupposition_test_name}")

            self.impress_eval(
                jsonl_path=presupposition_test_path,
                sentence1_field="sentence1",
                sentence2_field="sentence2",
                gold_label_field="gold_label",
                max_length=128,
            )

    def evaluate_impress_implicatures(self):
        implicatures_tests = {
            "connectives": "./outputs/IMPPRES/implicature/connectives.jsonl",
            "gradable_adjective": "./outputs/IMPPRES/implicature/gradable_adjective.jsonl",
            "gradable_verb": "./outputs/IMPPRES/implicature/gradable_verb.jsonl",
            "modals": "./outputs/IMPPRES/implicature/modals.jsonl",
            "numerals_2_3": "./outputs/IMPPRES/implicature/numerals_2_3.jsonl",
            "numerals_10_100": "./outputs/IMPPRES/implicature/numerals_10_100.jsonl",
            "quantifiers": "./outputs/IMPPRES/implicature/quantifiers.jsonl",
        }
        for implicature_test_name, implicature_test_path in implicatures_tests.items():
            print(f"Evaluating IMPRESS implicature test: {implicature_test_name}")

            self.impress_eval(
                jsonl_path=implicature_test_path,
                sentence1_field="sentence1",
                sentence2_field="sentence2",
                gold_label_field="gold_label_log",
                max_length=128,
            )


# ===== Example Usage =====

if __name__ == "__main__":
    ############################  ANLI_SECTION ##################################

    # # Step 1: Initialize
    # large_bert_anli = GeneralNLITrainer(
    #     # model_checkpoint="./anli_bert_nli_output", #"bert-base-uncased",
    #     model_checkpoint="./google_bert_bert_large_uncased_checkpoint",
    #     num_labels=3,
    #     max_length=128,
    #     batch_size=16,
    #     epochs=3,
    # )

    # # Step 2: Load dataset
    # large_bert_anli.load_dataset("anli")

    # # Step 3: Tokenize (fields "premise" and "hypothesis" are default for ANLI, change as needed)
    # large_bert_anli.tokenize_dataset(premise_field="premise", hypothesis_field="hypothesis")

    # # Step 4: Setup Trainer
    # large_bert_anli.set_trainer(train_split="train_r1", eval_split="dev_r1")

    # # Step 5: Train
    # large_bert_anli.train()

    # # Step 6: Evaluate (on validation split)
    # large_bert_anli.evaluate(eval_split="dev_r1")

    # large_bert_anli.evaluate_impress_presuppositions()
    # large_bert_anli.evaluate_impress_implicatures()

    # Step 7: Test (on test split, or any other)
    # large_bert_anli.test(test_split="test_r1")

    ############################  COMMITMENT_BANK_SECTION ##################################

    # def commitment_bank_map_label(ans):
    #     if ans >= 2:
    #         return 0  # entailment
    #     elif ans <= -2:
    #         return 2  # contradiction
    #     else:
    #         return 1  # neutral
    #
    ## Commitment Bank NLI dataset
    # commitment_bank_origin_df = pd.read_csv("CommitmentBank-All.csv")
    #
    # commitment_bank_new_df = pd.DataFrame()
    # commitment_bank_new_df['premise']    = commitment_bank_origin_df['Target']
    # commitment_bank_new_df['hypothesis'] = commitment_bank_origin_df['Prompt']
    # commitment_bank_new_df['label']      = commitment_bank_origin_df['Answer'].apply(commitment_bank_map_label)
    #
    ## save the new DataFrame to a CSV file
    # commitment_bank_new_df.to_csv("commitment_bank_nli_for_bert.csv", index=False)
    #
    # # Load the Commitment Bank new made dataset
    # commitment_bank_nli_df = pd.read_csv("commitment_bank_nli_for_bert.csv")
    # commitment_bank_nli_dataset = Dataset.from_pandas(commitment_bank_nli_df)
    #
    # cb_train, cb_val_test = train_test_split(commitment_bank_nli_df, test_size=0.2, random_state=42)
    # cb_val, cb_test = train_test_split(cb_val_test, test_size=0.5, random_state=42)
    #
    # # huggingface DatasetDict of Commitment Bank NLI dataset
    # commitment_bank_nli_data_dict = DatasetDict({
    #     "train": Dataset.from_pandas(cb_train),
    #     "validation": Dataset.from_pandas(cb_val),
    #     "test": Dataset.from_pandas(cb_test),
    # })
    #
    # # Step 1: Initialize
    # print("Initializing GeneralNLITrainer for [bert-base-uncased]...")
    # bert_commitment_bank_nli = GeneralNLITrainer(
    #     # model_checkpoint="./anli_r3_to_bert_commitment_bank", #"bert-base-uncased",
    #     model_checkpoint="bert-base-uncased",
    #     num_labels=3,
    #     max_length=128,
    #     batch_size=16,
    #     epochs=3,
    # )
    #
    # # convert label2id to a dictionary
    # bert_commitment_bank_nli.dataset = commitment_bank_nli_data_dict
    #
    #
    # # Step 3: Tokenize (fields "premise" and "hypothesis" are default for ANLI, change as needed)
    # bert_commitment_bank_nli.tokenize_dataset(premise_field="premise", hypothesis_field="hypothesis")
    #
    # # Step 4: Setup Trainer
    # bert_commitment_bank_nli.set_trainer(train_split="train", eval_split="validation")
    #
    # # Step 5: Train
    # # bert_commitment_bank_nli.train()
    #
    # # Step 6: Evaluate (on validation split)
    # # bert_commitment_bank_nli.evaluate(eval_split="test")
    #
    # bert_commitment_bank_nli.evaluate_impress_presuppositions()
    # bert_commitment_bank_nli.evaluate_impress_implicatures()

    ############################  NOPE_SECTION ##################################
    # label_map = {"E": 0, "N": 1, "C": 2}
    #
    # def encode_label(example):
    #     example["label"] = label_map[example["label"]]
    #     return example
    #
    # # Step 1: Initialize
    # bert_nope_nli = GeneralNLITrainer(
    #     model_checkpoint="./anli_r3_to_bert_commitment_bank",
    #     # model_checkpoint="bert-base-uncased",
    #     num_labels=3,
    #     max_length=128,
    #     batch_size=16,
    #     epochs=3,
    # )
    #
    # # Step 2: Load dataset
    # bert_nope_nli.load_dataset("tasksource/nope")
    #
    # for split in bert_nope_nli.dataset:
    #     bert_nope_nli.dataset[split] = bert_nope_nli.dataset[split].map(encode_label)
    #
    # # Step 3: Tokenize (fields "premise" and "hypothesis" are default for ANLI, change as needed)
    # bert_nope_nli.tokenize_dataset(premise_field="premise", hypothesis_field="hypothesis")
    #
    # # Step 4: Setup Trainer
    # bert_nope_nli.set_trainer(train_split="train", eval_split="test")
    #
    # # Step 5: Train
    # bert_nope_nli.train()
    #
    # # Step 6: Evaluate (on validation split)
    # bert_nope_nli.evaluate(eval_split="test")
    #
    # bert_nope_nli.evaluate_impress_presuppositions()
    # bert_nope_nli.evaluate_impress_implicatures()

    ###########################  MULTI_NLI_SECTION ##################################
    label_map = {"E": 0, "N": 1, "C": 2}
    
    
    def encode_label(example):
        example["label"] = label_map[example["label"]]
        return example
    

    # Step 1: Initialize
    bert_multinli_nli = GeneralNLITrainer(
        # model_checkpoint="google-bert_bert-large-uncased_nli_output",
        model_checkpoint="FacebookAI/roberta-large",
        num_labels=3,
        max_length=128,
        batch_size=16,
        epochs=3,
    )
    
    # Step 2: Load dataset.
    bert_multinli_nli.load_dataset("nyu-mll/multi_nli")
    
    # for split in bert_nope_nli.dataset:
    # bert_nope_nli.dataset[split] = bert_nope_nli.dataset[split].map(encode_label)
    
    # Step 3: Tokenize (fields "premise" and "hypothesis" are default for ANLI, change as needed)
    bert_multinli_nli.tokenize_dataset(premise_field="premise", hypothesis_field="hypothesis")
    
    # Step 4: Setup Trainer
    bert_multinli_nli.set_trainer(train_split="train", eval_split="validation_matched")
    
    # Step 5: Train
    bert_multinli_nli.train()
    
    # Step 6: Evaluate (on validation split)
    bert_multinli_nli.evaluate(eval_split="validation_matched")
    
    bert_multinli_nli.evaluate_impress_presuppositions()
    bert_multinli_nli.evaluate_impress_implicatures()

















