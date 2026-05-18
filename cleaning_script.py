# ============================================================
# Task 1 - Data Immersion & Wrangling
# ApexPlanet Software Pvt. Ltd. - Data Analytics Internship
# Dataset: Sample Superstore
# ============================================================

import pandas as pd
import numpy as np

print("=" * 60)
print("STEP 1: LOADING DATASET")
print("=" * 60)

df = pd.read_csv('Sample - Superstore.csv', encoding='latin1')
print(f"Dataset loaded successfully!")
print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")

# ============================================================
print("\n" + "=" * 60)
print("STEP 2: DATA QUALITY ASSESSMENT (Profiling)")
print("=" * 60)

print("\n--- Missing Values ---")
missing = df.isnull().sum()
print(missing[missing >= 0])

print(f"\n--- Duplicate Rows ---")
print(f"Total duplicates found: {df.duplicated().sum()}")

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- Numerical Summary ---")
print(df[['Sales', 'Quantity', 'Discount', 'Profit']].describe())

print("\n--- Outlier Detection (Sales column using IQR) ---")
Q1 = df['Sales'].quantile(0.25)
Q3 = df['Sales'].quantile(0.75)
IQR = Q3 - Q1
outliers = df[df['Sales'] > Q3 + 1.5 * IQR]
print(f"Sales outliers detected: {len(outliers)} rows (Sales > {round(Q3 + 1.5*IQR, 2)})")

print("\n--- Negative Profit Check ---")
neg_profit = df[df['Profit'] < 0]
print(f"Rows with negative profit (losses): {len(neg_profit)}")

print("\n--- Unique Category Values ---")
for col in ['Segment', 'Ship Mode', 'Region', 'Category', 'Sub-Category']:
    print(f"{col}: {list(df[col].unique())}")

# ============================================================
print("\n" + "=" * 60)
print("STEP 3: DATA CLEANING & TRANSFORMATION")
print("=" * 60)

# 3.1 Remove duplicates (none found but good practice)
before = len(df)
df = df.drop_duplicates()
print(f"\n[1] Duplicates removed: {before - len(df)} rows removed")

# 3.2 Convert date columns to proper datetime format
df['Order Date'] = pd.to_datetime(df['Order Date'], format='%m/%d/%Y', errors='coerce')
df['Ship Date'] = pd.to_datetime(df['Ship Date'], format='%m/%d/%Y', errors='coerce')
print(f"[2] Date columns converted: 'Order Date' and 'Ship Date' → datetime format")

# 3.3 Standardize text columns (strip whitespace, consistent casing)
text_cols = ['Customer Name', 'City', 'State', 'Product Name', 'Ship Mode', 
             'Segment', 'Region', 'Category', 'Sub-Category']
for col in text_cols:
    df[col] = df[col].str.strip().str.title()
print(f"[3] Text columns standardized (stripped whitespace, Title Case applied)")

# 3.4 Convert Postal Code to string (it's an ID, not a number)
df['Postal Code'] = df['Postal Code'].astype(str).str.zfill(5)
print(f"[4] Postal Code converted to string with leading zeros preserved")

# 3.5 Round financial columns to 2 decimal places
df['Sales']    = df['Sales'].round(2)
df['Profit']   = df['Profit'].round(2)
df['Discount'] = df['Discount'].round(2)
print(f"[5] Financial columns (Sales, Profit, Discount) rounded to 2 decimal places")

# 3.6 Flag outliers in Sales (don't remove, just flag)
df['Sales_Outlier_Flag'] = df['Sales'].apply(
    lambda x: 'Yes' if x > Q3 + 1.5 * IQR else 'No'
)
print(f"[6] Sales outlier flag added: 'Sales_Outlier_Flag' column (Yes/No)")

# 3.7 Flag loss-making orders
df['Is_Loss'] = df['Profit'].apply(lambda x: 'Yes' if x < 0 else 'No')
print(f"[7] Loss flag added: 'Is_Loss' column (Yes/No)")

# ============================================================
print("\n" + "=" * 60)
print("STEP 4: FEATURE ENGINEERING")
print("=" * 60)

# 4.1 Shipping duration in days
df['Shipping_Duration_Days'] = (df['Ship Date'] - df['Order Date']).dt.days
print(f"[1] 'Shipping_Duration_Days' created from Ship Date - Order Date")

# 4.2 Order Year and Month
df['Order_Year']  = df['Order Date'].dt.year
df['Order_Month'] = df['Order Date'].dt.month
df['Order_Month_Name'] = df['Order Date'].dt.strftime('%B')
print(f"[2] 'Order_Year', 'Order_Month', 'Order_Month_Name' extracted from Order Date")

# 4.3 Profit Margin percentage
df['Profit_Margin_%'] = ((df['Profit'] / df['Sales']) * 100).round(2)
print(f"[3] 'Profit_Margin_%' calculated as (Profit / Sales) * 100")

# 4.4 Revenue category (bucket sales into Low/Medium/High)
def sales_bucket(val):
    if val < 50:
        return 'Low'
    elif val < 500:
        return 'Medium'
    else:
        return 'High'

df['Sales_Category'] = df['Sales'].apply(sales_bucket)
print(f"[4] 'Sales_Category' created: Low (<50), Medium (50-500), High (>500)")

# ============================================================
print("\n" + "=" * 60)
print("STEP 5: SAVING CLEANED DATASET")
print("=" * 60)

df.to_csv('cleaned_superstore.csv', index=False)
print(f"Cleaned dataset saved as: cleaned_superstore.csv")
print(f"Final Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"New columns added: {df.shape[1] - 21} feature engineered columns")

print("\n" + "=" * 60)
print("DATA CLEANING COMPLETE!")
print("=" * 60)
print("\nSummary of changes:")
print("  - Dates standardized to datetime format")
print("  - Text columns cleaned and Title-cased")
print("  - Postal Code preserved as string")
print("  - Financial columns rounded to 2 decimals")
print("  - Outlier flags added (Sales_Outlier_Flag, Is_Loss)")
print("  - 5 new feature-engineered columns added")
print("    → Shipping_Duration_Days")
print("    → Order_Year, Order_Month, Order_Month_Name")
print("    → Profit_Margin_%")
print("    → Sales_Category")
