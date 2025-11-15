import argparse
import os
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed

import language_tool_python
import pandas as pd
import spacy
import torch
import math

from tqdm import tqdm
from transformers import GPT2Tokenizer, GPT2LMHeadModel


# בסיס מופשט
class GrammarChecker(ABC):
    @abstractmethod
    def check(self, input_sentence: str) -> dict:
        pass


# LanguageTool
class LanguageToolChecker(GrammarChecker):
    def __init__(self):
        self.tool = language_tool_python.LanguageTool('en-US')

    def check(self, input_sentence: str) -> dict:
        matches = self.tool.check(input_sentence)
        return {
            "tool": "LanguageTool",
            "errors": len(matches),
            "messages": [m.message for m in matches]
        }


# GPT-2 perplexity
class GPT2PerplexityChecker(GrammarChecker):
    def __init__(self):
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        self.model = GPT2LMHeadModel.from_pretrained('gpt2')
        self.model.eval()

    def check(self, input_sentence: str) -> dict:
        inputs = self.tokenizer(input_sentence, return_tensors='pt')
        with torch.no_grad():
            outputs = self.model(**inputs, labels=inputs['input_ids'])
            loss = outputs.loss
            perplexity = math.exp(loss.item())
        return {
            "tool": "GPT-2 Perplexity",
            "perplexity": round(perplexity, 2)
        }


# spaCy POS consistency
class SpaCyPOSChecker(GrammarChecker):
    def __init__(self):
        self.nlp = spacy.load("en_core_web_lg")

    def check(self, input_sentence: str) -> dict:
        doc = self.nlp(input_sentence)
        pos_tags = [(token.text, token.pos_) for token in doc]
        unusual_pos = [token for token in doc if token.pos_ == 'X']
        return {
            "tool": "spaCy POS",
            "tokens": pos_tags,
            "unusual": len(unusual_pos)
        }


# Pipeline
class GrammarPipeline:
    def __init__(self):
        self.checkers = []

    def add_checker(self, checker: GrammarChecker):
        self.checkers.append(checker)

    def is_sentence_grammatical(self, input_results: dict) -> bool:
        # 1. LanguageTool: אם יש שגיאות – לא תקני
        if input_results['tool'] == 'LanguageTool':
            if input_results["errors"] > 0:
                return False

        # 2. GPT-2: פרפלכסיטי גבוה מדי = לא טבעי תחבירית
        if input_results['tool'] == 'GPT-2 Perplexity':
            if input_results["perplexity"] > 100:
                return False

        # 3. spaCy: תגיות POS בלתי מזוהות = בעיה
        if input_results['tool'] == 'spaCy POS':
            if input_results["unusual"] > 0:
                return False

        return True

    def run(self, input_sentence: str) -> bool:
        curr_results = {}
        for checker in self.checkers:
            res = checker.check(input_sentence)
            if self.is_sentence_grammatical(res):
                return True
            else:
                return False


def parse_args():
    parser = argparse.ArgumentParser(description="Check grammar of sentences.")
    parser.add_argument("--input_file_location", required=True, help="Path to input CSV file")
    parser.add_argument("--max_rows", type=int, default=None, help="Max number of rows to process")
    parser.add_argument("--output_file_location", default=None, help="Path to output CSV file (default: same as input with suffix)")

    return parser.parse_args()
def process_column(sentences, column_name, pipeline, max_workers=5):
    sentence_list = sentences[column_name].tolist()
    validity_results = [None] * len(sentence_list)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(pipeline.run, sentence): i for i, sentence in enumerate(sentence_list)}
        valid_count, invalid_count = 0, 0

        for i, future in enumerate(tqdm(as_completed(futures), total=len(futures), desc=f"Checking {column_name}")):
            idx = futures[future]
            try:
                is_valid = future.result()
                validity_results[idx] = is_valid
                if is_valid:
                    valid_count += 1
                else:
                    invalid_count += 1

                if (i + 1) % 100 == 0:
                    print(f"\n📊 {column_name} — Checked {i+1}: {valid_count} ✅ valid, {invalid_count} ❌ not valid")
            except Exception as e:
                print(f"❗ Error in {column_name} sentence {idx}: {e}")
                validity_results[idx] = False
                invalid_count += 1

    sentences[f"{column_name}_Valid"] = validity_results
    return sentences


if __name__ == "__main__":
    args = parse_args()

    input_path = args.input_file_location
    output_path = args.output_file_location or os.path.splitext(input_path)[0] + "_with_validity.csv"
    max_rows = args.max_rows

    pipeline = GrammarPipeline()
    pipeline.add_checker(LanguageToolChecker())
    pipeline.add_checker(GPT2PerplexityChecker())
    pipeline.add_checker(SpaCyPOSChecker())

    sentences = pd.read_csv(input_path)
    if max_rows:
        sentences = sentences[:max_rows]

    if "Premise" in sentences.columns:
        sentences = process_column(sentences, "Premise", pipeline)

    if "Hypothesis" in sentences.columns:
        sentences = process_column(sentences, "Hypothesis", pipeline)

    sentences.to_csv(output_path, index=False)
    print(f"\n✅ Done! Results saved to: {output_path}")