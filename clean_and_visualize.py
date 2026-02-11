import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set aesthetics
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.figsize'] = (12, 6)

def clean_and_visualize(file_path):
    # Load dataset
    df = pd.read_csv(file_path)
    print(f"Initial shape: {df.shape}")

    # 1. Visualization before cleaning
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Age Distribution
    sns.histplot(df['age'], kde=True, ax=axes[0, 0], color='skyblue')
    axes[0, 0].set_title('Age Distribution (Original)')
    
    sns.boxplot(x=df['age'], ax=axes[0, 1], color='skyblue')
    axes[0, 1].set_title('Age Box Plot (Original)')
    
    # Result Distribution
    sns.histplot(df['result'], kde=True, ax=axes[1, 0], color='salmon')
    axes[1, 0].set_title('Result Distribution (Original)')
    
    sns.boxplot(x=df['result'], ax=axes[1, 1], color='salmon')
    axes[1, 1].set_title('Result Box Plot (Original)')
    
    plt.tight_layout()
    plt.savefig('distribution_before_cleaning.png')
    print("Saved 'distribution_before_cleaning.png'")

    # 2. Outlier Handling using IQR
    for col in ['age', 'result']:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        print(f"Found {len(outliers)} outliers in '{col}' (Bounds: {lower_bound:.2f} to {upper_bound:.2f})")
        
        # Capping outliers (Winsorization) instead of dropping to keep data
        df[col] = np.where(df[col] < lower_bound, lower_bound, 
                  np.where(df[col] > upper_bound, upper_bound, df[col]))

    # 3. Visualization after cleaning
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    sns.histplot(df['age'], kde=True, ax=axes[0, 0], color='teal')
    axes[0, 0].set_title('Age Distribution (Cleaned)')
    
    sns.boxplot(x=df['age'], ax=axes[0, 1], color='teal')
    axes[0, 1].set_title('Age Box Plot (Cleaned)')
    
    sns.histplot(df['result'], kde=True, ax=axes[1, 0], color='darkred')
    axes[1, 0].set_title('Result Distribution (Cleaned)')
    
    sns.boxplot(x=df['result'], ax=axes[1, 1], color='darkred')
    axes[1, 1].set_title('Result Box Plot (Cleaned)')
    
    plt.tight_layout()
    plt.savefig('distribution_after_cleaning.png')
    print("Saved 'distribution_after_cleaning.png'")
    
    # Save cleaned data
    df.to_csv('cleaned_train.csv', index=False)
    print("Saved cleaned data to 'cleaned_train.csv'")

if __name__ == "__main__":
    clean_and_visualize('d:/Autism Prediction/train.csv')
