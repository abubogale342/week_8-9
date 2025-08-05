import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from scipy import stats

def plot_bivariate_analysis(df, x_col, y_col, output_dir='plots', figsize=(12, 8), 
                          dpi=100, hue=None, sample_size=None, **kwargs):
    """
    Create and save bivariate analysis plots for two variables.
    
    Parameters:
    -----------
    df : pandas DataFrame
        Input dataframe containing the data
    x_col : str
        Name of the first variable (x-axis)
    y_col : str
        Name of the second variable (y-axis)
    output_dir : str, optional
        Directory to save the plots
    figsize : tuple, optional
        Figure size (width, height) in inches
    dpi : int, optional
        Dots per inch for the output figure
    hue : str, optional
        Variable in data to map plot aspects to different colors
    sample_size : int, optional
        Number of rows to sample if dataset is large
    **kwargs : dict
        Additional keyword arguments passed to the plotting functions
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Sample the data if specified
    if sample_size and len(df) > sample_size:
        df_sample = df.sample(sample_size, random_state=42)
    else:
        df_sample = df.copy()
    
    # Initialize plot
    plt.figure(figsize=figsize, dpi=dpi)
    
    # Get data types
    x_dtype = df[x_col].dtype
    y_dtype = df[y_col].dtype
    
    # Case 1: Both variables are numeric
    if np.issubdtype(x_dtype, np.number) and np.issubdtype(y_dtype, np.number):
        # Create a figure with multiple subplots
        fig, axes = plt.subplots(2, 2, figsize=(figsize[0], figsize[1]*1.5))
        fig.suptitle(f'Bivariate Analysis: {x_col} vs {y_col}', y=1.02)
        
        # Scatter plot
        sns.scatterplot(data=df_sample, x=x_col, y=y_col, hue=hue, alpha=0.6, ax=axes[0,0], **kwargs)
        axes[0,0].set_title('Scatter Plot')
        
        # Hexbin plot for large datasets
        if len(df_sample) > 1000:
            axes[0,1].hexbin(df_sample[x_col], df_sample[y_col], gridsize=30, cmap='viridis')
            axes[0,1].set_title('Hexbin Plot (Density)')
        else:
            sns.kdeplot(data=df_sample, x=x_col, y=y_col, ax=axes[0,1], fill=True, cmap='viridis')
            axes[0,1].set_title('Density Plot')
        
        # Calculate correlation
        corr = df[[x_col, y_col]].corr().iloc[0,1]
        corr_text = f'Correlation: {corr:.2f}'
        
        # Add correlation text
        fig.text(0.5, 0.01, corr_text, ha='center', fontsize=12, 
                bbox=dict(facecolor='white', alpha=0.5))
        
        # Boxplot by quantiles of x
        df_sample[f'{x_col}_bins'] = pd.qcut(df_sample[x_col], q=5, duplicates='drop')
        sns.boxplot(data=df_sample, x=f'{x_col}_bins', y=y_col, ax=axes[1,0])
        axes[1,0].set_title(f'Boxplot by {x_col} Quantiles')
        axes[1,0].tick_params(axis='x', rotation=45)
        
        # Regression plot
        sns.regplot(data=df_sample, x=x_col, y=y_col, scatter_kws={'alpha':0.3}, 
                   line_kws={'color':'red'}, ax=axes[1,1])
        axes[1,1].set_title('Regression Plot')
        
        plt.tight_layout()
        
    # Case 2: One numeric, one categorical
    elif np.issubdtype(x_dtype, np.number) != np.issubdtype(y_dtype, np.number):
        # Determine which variable is categorical
        if np.issubdtype(x_dtype, np.number):
            num_col, cat_col = x_col, y_col
            fig, axes = plt.subplots(1, 2, figsize=figsize)
        else:
            num_col, cat_col = y_col, x_col
            fig, axes = plt.subplots(2, 1, figsize=(figsize[0], figsize[1]*1.5))
        
        fig.suptitle(f'Bivariate Analysis: {x_col} vs {y_col}', y=1.02)
        
        # Boxplot
        sns.boxplot(data=df_sample, x=cat_col, y=num_col, ax=axes[0])
        axes[0].set_title(f'Boxplot of {num_col} by {cat_col}')
        axes[0].tick_params(axis='x', rotation=45)
        
        # Violin plot or count plot
        if len(df_sample[cat_col].unique()) <= 10:  # For few categories
            sns.violinplot(data=df_sample, x=cat_col, y=num_col, ax=axes[1])
            axes[1].set_title(f'Distribution of {num_col} by {cat_col}')
        else:
            # For many categories, show top N categories
            top_cats = df_sample[cat_col].value_counts().nlargest(10).index
            df_top = df_sample[df_sample[cat_col].isin(top_cats)]
            sns.boxplot(data=df_top, x=cat_col, y=num_col, ax=axes[1])
            axes[1].set_title(f'Top 10 {cat_col} by count')
        
        plt.tight_layout()
    
    # Case 3: Both variables are categorical
    else:
        # Create a crosstab heatmap
        crosstab = pd.crosstab(df[x_col], df[y_col], normalize='index') * 100
        
        plt.figure(figsize=(max(10, len(crosstab.columns)*1.5), 
                           max(6, len(crosstab)*0.5)))
        sns.heatmap(crosstab, annot=True, fmt='.1f%', cmap='YlGnBu')
        plt.title(f'Heatmap of {x_col} vs {y_col} (%)')
        plt.tight_layout()
    
    # Save the plot
    safe_x = "".join([c if c.isalnum() else "_" for c in str(x_col)])
    safe_y = "".join([c if c.isalnum() else "_" for c in str(y_col)])
    output_path = os.path.join(output_dir, f'bivariate_{safe_x}_vs_{safe_y}.png')
    plt.savefig(output_path, bbox_inches='tight', dpi=dpi)
    plt.close()
    
    return {'plot_path': output_path}

def plot_correlation_matrix(df, output_dir='plots', figsize=(15, 12), dpi=100, 
                          method='pearson', annot=True, cmap='coolwarm'):
    """
    Create and save a correlation matrix heatmap for numeric columns.
    
    Parameters:
    -----------
    df : pandas DataFrame
        Input dataframe containing numeric data
    output_dir : str, optional
        Directory to save the plot
    figsize : tuple, optional
        Figure size (width, height) in inches
    dpi : int, optional
        Dots per inch for the output figure
    method : str, optional
        Correlation method: 'pearson', 'kendall', or 'spearman'
    annot : bool, optional
        Whether to annotate the heatmap with correlation values
    cmap : str, optional
        Colormap for the heatmap
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate correlation matrix
    corr = df.select_dtypes(include=[np.number]).corr(method=method)
    
    # Generate a mask for the upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    # Set up the matplotlib figure
    plt.figure(figsize=figsize, dpi=dpi)
    
    # Generate a custom diverging colormap
    sns.heatmap(corr, mask=mask, cmap=cmap, vmax=1.0, vmin=-1.0, center=0,
                square=True, linewidths=.5, annot=annot, fmt='.2f',
                cbar_kws={"shrink": .8})
    
    plt.title(f'Correlation Matrix ({method.capitalize()})')
    
    # Save the plot
    output_path = os.path.join(output_dir, 'correlation_matrix.png')
    plt.savefig(output_path, bbox_inches='tight', dpi=dpi)
    plt.close()
    
    return {'plot_path': output_path}