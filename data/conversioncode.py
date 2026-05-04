import pandas as pd

# Load your dataset (Excel or CSV)
df = pd.read_csv("mail_data.csv")  # or pd.read_csv()

# Rename columns
df = df.rename(columns={
    "Message": "text",
    "Category": "label"
})

# Convert labels
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# Remove nulls
df = df.dropna()

# Save cleaned dataset
df.to_csv("clean_dataset.csv", index=False)

print("Dataset ready ✅")