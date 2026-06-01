import pandas as pd

# Load files
trades = pd.read_csv("historical_data.csv")
sentiment = pd.read_csv("fear_greed_index.csv")

# Convert dates
trades['Date'] = pd.to_datetime(
    trades['Timestamp IST'],
    format='%d-%m-%Y %H:%M'
).dt.date

sentiment['Date'] = pd.to_datetime(
    sentiment['date']
).dt.date

# Merge datasets
merged = pd.merge(
    trades,
    sentiment[['Date', 'classification', 'value']],
    on='Date',
    how='left'
)

print(merged.head())
print("\nMerged Shape:", merged.shape)

print(
    merged['classification']
    .isnull()
    .sum()
)

print(
    merged.groupby(
        'classification'
    )['Closed PnL']
    .agg(['count','mean','sum'])
    .sort_values(
        by='sum',
        ascending=False
    )
)

import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(10,6))

sns.barplot(
    data=merged,
    x='classification',
    y='Closed PnL'
)

plt.title(
    'Average Profit by Market Sentiment'
)

plt.xticks(rotation=45)

plt.show()

merged['Win'] = merged['Closed PnL'] > 0

win_rate = merged.groupby(
    'classification'
)['Win'].mean() * 100

print(win_rate)

profit_summary = merged.groupby(
    'classification'
)['Closed PnL'].agg(
    ['count', 'mean', 'sum']
)

print(profit_summary)

import matplotlib.pyplot as plt

merged.groupby(
    'classification'
)['Closed PnL'].sum().plot(
    kind='bar',
    figsize=(10,6)
)

plt.title("Total Profit by Market Sentiment")
plt.ylabel("Total Closed PnL")
plt.tight_layout()
plt.show()

merged['classification'].value_counts().plot(
    kind='bar',
    figsize=(10,6)
)

plt.title("Number of Trades by Sentiment")
plt.ylabel("Trade Count")
plt.tight_layout()
plt.show()

print(merged.columns)

import seaborn as sns

sns.barplot(
    data=merged,
    x='Side',
    y='Closed PnL'
)

plt.title("Average Profit by Side")
plt.show()
