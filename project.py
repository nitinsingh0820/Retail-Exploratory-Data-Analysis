import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("images", exist_ok=True)

# Load Dataset
df = pd.read_csv("superstore.csv", encoding="latin1")

print("========== DATASET SUMMARY ==========")
print(df.describe())

# -----------------------
# Correlation Analysis
# -----------------------

corr = df[["Sales", "Profit", "Quantity", "Discount"]].corr()

print("\n========== CORRELATION MATRIX ==========")
print(corr)

# -----------------------
# Heatmap
# -----------------------

plt.figure(figsize=(6,5))

plt.imshow(corr, cmap="coolwarm")

plt.colorbar()

plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
plt.yticks(range(len(corr.columns)), corr.columns)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("images/correlation_heatmap.png")

plt.show()

# -----------------------
# Sales by Category
# -----------------------

sales_category = df.groupby("Category")["Sales"].sum()

plt.figure(figsize=(8,5))

sales_category.plot(kind="bar")

plt.title("Sales by Category")
plt.ylabel("Total Sales")

plt.tight_layout()

plt.savefig("images/sales_by_category.png")

plt.show()

# -----------------------
# Profit by Region
# -----------------------

profit_region = df.groupby("Region")["Profit"].sum()

plt.figure(figsize=(8,5))

profit_region.plot(kind="bar")

plt.title("Profit by Region")
plt.ylabel("Total Profit")

plt.tight_layout()

plt.savefig("images/profit_by_region.png")

plt.show()

print("\nEDA Project Completed Successfully!")
