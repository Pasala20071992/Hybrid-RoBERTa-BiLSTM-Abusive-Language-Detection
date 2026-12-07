
import pandas as pd
from baseline.preprocessing.preprocess import preprocess_text


# Load original Aggression dataset
input_file = "baseline/data/Agression_dataset.csv"

df = pd.read_csv(input_file)

print("Original dataset shape:", df.shape)


# Check required columns
if "content" not in df.columns or "annotation" not in df.columns:
    raise ValueError("Required columns are missing")


# Apply preprocessing to every text
print("\nProcessing texts...")

df["processed_text"] = df["content"].apply(preprocess_text)


# Save processed dataset
output_file = "baseline/data/aggression_processed.csv"

df.to_csv(output_file, index=False)


# Display results
print("\nProcessing completed.")
print("Processed dataset shape:", df.shape)
print("Saved to:", output_file)

print("\nMissing original texts:", df["content"].isna().sum())
print("Missing processed texts:", df["processed_text"].isna().sum())
print("Missing labels:", df["annotation"].isna().sum())


# Display label distribution
print("\nClass distribution:")
print(df["annotation"].value_counts().sort_index())


# Display first 5 processed records
print("\nFirst 5 processed records:")

for i in range(5):

    print("\nOriginal:")
    print(df.loc[i, "content"])

    print("Processed:")
    print(df.loc[i, "processed_text"])

    print("Label:", df.loc[i, "annotation"])
