import json
import re
import string
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
from openai import OpenAI
from rapidfuzz import fuzz


@dataclass
class MatchingConfig:
    # Input column names
    name_column: str = "product_name"
    price_column: str = "price"
    category_column: str = "category"

    # OpenAI models
    translation_model: str = "gpt-4.1-mini"
    decision_model: str = "gpt-4.1-mini"
    embedding_model: str = "text-embedding-3-small"

    # Candidate generation threshold
    candidate_embedding_threshold: float = 0.75

    # Final decision thresholds
    low_match_threshold: float = 0.55
    high_match_threshold: float = 0.85

    # Similarity weights
    embedding_weight: float = 0.5
    fuzzy_weight: float = 0.3
    jaccard_weight: float = 0.2

    # Batch sizes
    embedding_batch_size: int = 100

    # Optional behavior
    drop_exact_duplicates: bool = True
    include_empty_values_in_unified_text: bool = False


class UnionFind:
    def __init__(self, items: List[int]):
        self.parent = {item: item for item in items}
        self.rank = {item: 0 for item in items}

    def find(self, item: int) -> int:
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, a: int, b: int) -> None:
        root_a = self.find(a)
        root_b = self.find(b)

        if root_a == root_b:
            return

        if self.rank[root_a] < self.rank[root_b]:
            self.parent[root_a] = root_b
        elif self.rank[root_a] > self.rank[root_b]:
            self.parent[root_b] = root_a
        else:
            self.parent[root_b] = root_a
            self.rank[root_a] += 1


class ProductMatcher:
    def __init__(self, client: OpenAI, config: MatchingConfig):
        self.client = client
        self.config = config

    # -----------------------------
    # Basic text cleaning utilities
    # -----------------------------
    def normalize_text(self, text: Any) -> str:
        """
        Normalize text by:
        - converting to string
        - lowercasing
        - removing punctuation
        - standardizing whitespace
        - normalizing common number/unit patterns
        """
        if pd.isna(text):
            return ""

        text = str(text).strip().lower()

        # Replace punctuation with spaces
        punctuation_pattern = f"[{re.escape(string.punctuation)}]"
        text = re.sub(punctuation_pattern, " ", text)

        # Normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # Normalize common storage / memory / size patterns
        text = re.sub(r"(\d+)\s*gb\b", r"\1gb", text)
        text = re.sub(r"(\d+)\s*tb\b", r"\1tb", text)
        text = re.sub(r"(\d+)\s*mb\b", r"\1mb", text)
        text = re.sub(r"(\d+(?:\.\d+)?)\s*inch\b", r"\1inch", text)
        text = re.sub(r"(\d+(?:\.\d+)?)\s*in\b", r"\1inch", text)

        return text

    def tokenize(self, text: str) -> List[str]:
        if not text:
            return []
        return text.split()

    # -----------------------------
    # OpenAI: translation
    # -----------------------------
    def translate_product_name(self, product_name: str) -> str:
        """
        Translate product name to concise normalized English.
        Keeps product meaning and technical identifiers.
        """
        if not product_name or not str(product_name).strip():
            return ""

        prompt = f"""
Translate the following product title into normalized English.

Rules:
- Preserve brand, model, technical identifiers, numbers, storage sizes, colors and version names.
- Do not add information that does not appear in the input.
- Keep the output concise and product-oriented.
- Return only the translated title, with no explanations.

Input:
{product_name}
""".strip()

        response = self.client.responses.create(
            model=self.config.translation_model,
            input=prompt
        )

        translated = response.output_text.strip()
        return self.normalize_text(translated)

    # -----------------------------
    # Unified representation
    # -----------------------------
    def build_unified_text(self, row: pd.Series) -> str:
        """
        Build one unified text field from:
        - category
        - translated product name
        - all other available fields as key=value pairs
        """
        parts = []

        category_value = row.get(self.config.category_column, "")
        translated_name = row.get("translated_product_name", "")

        if category_value:
            parts.append(f"{self.config.category_column}={self.normalize_text(category_value)}")

        if translated_name:
            parts.append(f"title={self.normalize_text(translated_name)}")

        for column, value in row.items():
            if column in {
                self.config.name_column,
                self.config.price_column,
                self.config.category_column,
                "translated_product_name",
                "unified_text",
                "row_id",
                "group_id"
            }:
                continue

            if pd.isna(value) or str(value).strip() == "":
                if self.config.include_empty_values_in_unified_text:
                    parts.append(f"{column}=")
                continue

            normalized_value = self.normalize_text(value)
            if normalized_value:
                parts.append(f"{column}={normalized_value}")

        return " | ".join(parts)

    # -----------------------------
    # Similarity metrics
    # -----------------------------
    def compute_jaccard_similarity(self, text_a: str, text_b: str) -> float:
        tokens_a = set(self.tokenize(text_a))
        tokens_b = set(self.tokenize(text_b))

        if not tokens_a and not tokens_b:
            return 1.0
        if not tokens_a or not tokens_b:
            return 0.0

        intersection = len(tokens_a.intersection(tokens_b))
        union = len(tokens_a.union(tokens_b))

        return intersection / union if union > 0 else 0.0

    def compute_fuzzy_similarity(self, text_a: str, text_b: str) -> float:
        """
        Token-based fuzzy similarity using token_set_ratio.
        Output is normalized to [0, 1].
        """
        return fuzz.token_set_ratio(text_a, text_b) / 100.0

    def compute_embedding_similarity(self, emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        """
        Cosine similarity between two embedding vectors.
        """
        norm_a = np.linalg.norm(emb_a)
        norm_b = np.linalg.norm(emb_b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return float(np.dot(emb_a, emb_b) / (norm_a * norm_b))

    def compute_weighted_similarity_score(
        self,
        jaccard_score: float,
        fuzzy_score: float,
        embedding_score: float
    ) -> float:
        score = (
            self.config.jaccard_weight * jaccard_score +
            self.config.fuzzy_weight * fuzzy_score +
            self.config.embedding_weight * embedding_score
        )
        return score

    # -----------------------------
    # OpenAI: embeddings
    # -----------------------------
    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Get embeddings for a list of texts using OpenAI.
        """
        all_embeddings = []

        for i in range(0, len(texts), self.config.embedding_batch_size):
            batch = texts[i:i + self.config.embedding_batch_size]

            response = self.client.embeddings.create(
                model=self.config.embedding_model,
                input=batch
            )

            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)

        return np.array(all_embeddings)

    # -----------------------------
    # Candidate generation
    # -----------------------------
    def generate_candidate_pairs_within_category(
        self,
        category_df: pd.DataFrame
    ) -> List[Tuple[int, int]]:
        """
        Compare all record pairs inside one category using embedding similarity.
        Keep only pairs above candidate threshold.
        """
        if len(category_df) < 2:
            return []

        row_ids = category_df["row_id"].tolist()
        embeddings = np.stack(category_df["embedding"].values)

        candidate_pairs = []

        for i, j in combinations(range(len(category_df)), 2):
            sim = self.compute_embedding_similarity(embeddings[i], embeddings[j])

            if sim >= self.config.candidate_embedding_threshold:
                candidate_pairs.append((row_ids[i], row_ids[j]))

        return candidate_pairs

    def generate_all_candidate_pairs(self, df: pd.DataFrame) -> List[Tuple[int, int]]:
        """
        Generate candidate pairs category by category.
        """
        all_pairs = []

        for _, category_df in df.groupby(self.config.category_column):
            category_pairs = self.generate_candidate_pairs_within_category(category_df)
            all_pairs.extend(category_pairs)

        return all_pairs

    # -----------------------------
    # OpenAI: ambiguous decision
    # -----------------------------
    def llm_match_decision(
        self,
        record_a: Dict[str, Any],
        record_b: Dict[str, Any],
        score_details: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Use LLM as a supporting decision layer for ambiguous pairs.
        Returns JSON:
        {
            "is_same_product": true/false,
            "confidence": 0.0-1.0,
            "reason": "..."
        }
        """
        prompt = f"""
You are helping decide whether two e-commerce product listings refer to the exact same commercial product.

Important rules:
- If the listings clearly refer to different variants of the same line (for example different storage size, different model version, different capacity), treat them as different products.
- Spelling differences, Hebrew/English differences, word order differences and minor formatting differences do not matter.
- Use only the information given.
- If the evidence is weak, be conservative.

Return valid JSON only in this exact format:
{{
  "is_same_product": true,
  "confidence": 0.0,
  "reason": "short explanation"
}}

Record A:
{json.dumps(record_a, ensure_ascii=False, indent=2)}

Record B:
{json.dumps(record_b, ensure_ascii=False, indent=2)}

Similarity details:
{json.dumps(score_details, ensure_ascii=False, indent=2)}
""".strip()

        response = self.client.responses.create(
            model=self.config.decision_model,
            input=prompt
        )

        raw_text = response.output_text.strip()

        try:
            result = json.loads(raw_text)
        except json.JSONDecodeError:
            result = {
                "is_same_product": False,
                "confidence": 0.0,
                "reason": "Failed to parse LLM response as JSON."
            }

        return result

    # -----------------------------
    # Pair evaluation
    # -----------------------------
    def evaluate_candidate_pair(
        self,
        row_a: pd.Series,
        row_b: pd.Series
    ) -> Dict[str, Any]:
        """
        Evaluate one candidate pair using:
        - embedding similarity
        - jaccard similarity
        - token_set fuzzy similarity
        - weighted score
        - threshold-based decision
        - LLM fallback for ambiguous range
        """
        text_a = row_a["unified_text"]
        text_b = row_b["unified_text"]

        emb_a = row_a["embedding"]
        emb_b = row_b["embedding"]

        embedding_score = self.compute_embedding_similarity(emb_a, emb_b)
        jaccard_score = self.compute_jaccard_similarity(text_a, text_b)
        fuzzy_score = self.compute_fuzzy_similarity(text_a, text_b)

        final_score = self.compute_weighted_similarity_score(
            jaccard_score=jaccard_score,
            fuzzy_score=fuzzy_score,
            embedding_score=embedding_score
        )

        score_details = {
            "embedding_score": round(embedding_score, 4),
            "jaccard_score": round(jaccard_score, 4),
            "fuzzy_score": round(fuzzy_score, 4),
            "final_score": round(final_score, 4)
        }

        if final_score >= self.config.high_match_threshold:
            return {
                "row_id_a": row_a["row_id"],
                "row_id_b": row_b["row_id"],
                "is_match": True,
                "decision_source": "score_high_threshold",
                "score_details": score_details
            }

        if final_score < self.config.low_match_threshold:
            return {
                "row_id_a": row_a["row_id"],
                "row_id_b": row_b["row_id"],
                "is_match": False,
                "decision_source": "score_low_threshold",
                "score_details": score_details
            }

        record_a = row_a.to_dict()
        record_b = row_b.to_dict()

        llm_result = self.llm_match_decision(
            record_a=record_a,
            record_b=record_b,
            score_details=score_details
        )

        return {
            "row_id_a": row_a["row_id"],
            "row_id_b": row_b["row_id"],
            "is_match": bool(llm_result.get("is_same_product", False)),
            "decision_source": "llm_fallback",
            "score_details": score_details,
            "llm_confidence": llm_result.get("confidence"),
            "llm_reason": llm_result.get("reason")
        }

    def resolve_all_matches(
        self,
        df: pd.DataFrame,
        candidate_pairs: List[Tuple[int, int]]
    ) -> List[Dict[str, Any]]:
        """
        Evaluate all candidate pairs and return pair-level match decisions.
        """
        results = []
        row_lookup = df.set_index("row_id")

        for row_id_a, row_id_b in candidate_pairs:
            row_a = row_lookup.loc[row_id_a]
            row_b = row_lookup.loc[row_id_b]

            pair_result = self.evaluate_candidate_pair(row_a, row_b)
            results.append(pair_result)

        return results

    # -----------------------------
    # Grouping
    # -----------------------------
    def build_product_groups(
        self,
        df: pd.DataFrame,
        match_results: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        Build product groups using Union-Find based on matched pairs.
        """
        uf = UnionFind(df["row_id"].tolist())

        for result in match_results:
            if result["is_match"]:
                uf.union(result["row_id_a"], result["row_id_b"])

        df = df.copy()
        df["group_id"] = df["row_id"].apply(uf.find)

        return df

    # -----------------------------
    # Aggregation
    # -----------------------------
    def aggregate_min_price_per_group(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate grouped products and extract minimum price per group.
        """
        grouped = (
            df.groupby("group_id")
            .agg(
                category=(self.config.category_column, "first"),
                representative_name=("translated_product_name", "first"),
                min_price=(self.config.price_column, "min"),
                listing_count=("row_id", "count"),
                row_ids=("row_id", lambda x: list(x))
            )
            .reset_index()
        )

        return grouped

    # -----------------------------
    # Preprocessing pipeline
    # -----------------------------
    def preprocess_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Full preprocessing:
        - keep copy
        - drop exact duplicates if configured
        - add row_id
        - translate product name
        - normalize translated product name
        - build unified text
        - create embeddings
        """
        df = df.copy()

        if self.config.drop_exact_duplicates:
            df = df.drop_duplicates().reset_index(drop=True)

        required_columns = {
            self.config.name_column,
            self.config.price_column,
            self.config.category_column
        }
        missing_columns = required_columns - set(df.columns)
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        df["row_id"] = range(len(df))

        # Translate product names
        df["translated_product_name"] = df[self.config.name_column].apply(self.translate_product_name)

        # Normalize category
        df[self.config.category_column] = df[self.config.category_column].apply(self.normalize_text)

        # Build unified text
        df["unified_text"] = df.apply(self.build_unified_text, axis=1)

        # Create embeddings
        embeddings = self.get_embeddings(df["unified_text"].tolist())
        df["embedding"] = list(embeddings)

        return df

    # -----------------------------
    # End-to-end pipeline
    # -----------------------------
    def run(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]], pd.DataFrame]:
        """
        Full pipeline:
        1. preprocess data
        2. generate candidate pairs
        3. evaluate matches
        4. group matched records
        5. aggregate min price per group

        Returns:
        - processed_df_with_groups
        - pairwise_match_results
        - grouped_output_df
        """
        processed_df = self.preprocess_dataframe(df)
        candidate_pairs = self.generate_all_candidate_pairs(processed_df)
        match_results = self.resolve_all_matches(processed_df, candidate_pairs)
        grouped_df = self.build_product_groups(processed_df, match_results)
        output_df = self.aggregate_min_price_per_group(grouped_df)

        return grouped_df, match_results, output_df


def main():
    # Example input data
    sample_data = [
        {
            "product_name": "סמסונג גלקסי S23 128 גיגה שחור",
            "price": 2999,
            "category": "smartphones",
            "seller": "Store A",
            "color": "black",
            "storage": "128GB"
        },
        {
            "product_name": "Samsung Galaxy S23 128GB Black",
            "price": 2899,
            "category": "smartphones",
            "seller": "Store B",
            "color": "Black",
            "storage": "128 GB"
        },
        {
            "product_name": "Samsung Galaxy S23 256GB Black",
            "price": 3299,
            "category": "smartphones",
            "seller": "Store C",
            "color": "Black",
            "storage": "256GB"
        },
        {
            "product_name": "Tornado X Power 1HP Inverter",
            "price": 1890,
            "category": "air_conditioners",
            "seller": "Store D",
            "power": "1HP",
            "technology": "Inverter"
        }
    ]

    df = pd.DataFrame(sample_data)

    client = OpenAI(api_key="YOUR_OPENAI_API_KEY")

    config = MatchingConfig(
        name_column="product_name",
        price_column="price",
        category_column="category",
        candidate_embedding_threshold=0.75,
        low_match_threshold=0.55,
        high_match_threshold=0.85,
        embedding_weight=0.5,
        fuzzy_weight=0.3,
        jaccard_weight=0.2
    )

    matcher = ProductMatcher(client=client, config=config)

    grouped_df, match_results, output_df = matcher.run(df)

    print("\n=== Pairwise Match Results ===")
    for result in match_results:
        print(json.dumps(result, indent=2, ensure_ascii=False))

    print("\n=== Records With Group IDs ===")
    print(grouped_df[[
        "row_id",
        config.name_column,
        "translated_product_name",
        config.category_column,
        config.price_column,
        "group_id"
    ]])

    print("\n=== Final Grouped Output ===")
    print(output_df)


if __name__ == "__main__":
    main()