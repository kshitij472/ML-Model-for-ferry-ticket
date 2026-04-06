import pandas as pd

# Load data
df = pd.read_csv("data.csv")

# Convert time
df['Timestamp'] = pd.to_datetime(df['Timestamp'])

# Sort (IMPORTANT)
df = df.sort_values('Timestamp')

# Set index
df.set_index('Timestamp', inplace=True)

# Fix missing values
df = df.asfreq('15T')
df = df.interpolate()

# Drop useless column
df = df.drop(columns=['_id'])

print(df.head())
print(df.tail())