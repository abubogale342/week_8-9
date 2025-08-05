import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_univariate_analysis(df, column, output_dir='plots', figsize=(10, 6), bins=30, 
                           rotation=45, target=None, target_positive=1, dpi=100):
    """
    Create and save univariate analysis plots for a given column.
    
    Parameters:
    -----------
    df : pandas DataFrame
        Input dataframe containing the data
    column : str
        Column name to analyze
    output_dir : str, optional
        Directory to save the plots
    figsize : tuple, optional
        Figure size (width, height) in inches
    bins : int, optional
        Number of bins for histogram
    rotation : int, optional
        Rotation angle for x-axis labels
    target : str, optional
        Target variable for conditional distributions
    target_positive : int/str, optional
        Value indicating positive class in target variable
    dpi : int, optional
        Dots per inch for the output figure
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Main distribution plot
    plt.figure(figsize=figsize, dpi=dpi)
    
    # Check if the column is numeric
    if np.issubdtype(df[column].dtype, np.number):
        # For numeric columns
        plt.subplot(2, 1, 1)
        sns.histplot(data=df, x=column, bins=bins, kde=True)
        plt.title(f'Distribution of {column}')
        plt.axvline(df[column].mean(), color='r', linestyle='--', label='Mean')
        plt.axvline(df[column].median(), color='g', linestyle='-', label='Median')
        plt.legend()
        
        plt.subplot(2, 1, 2)
        sns.boxplot(x=df[column])
        plt.title(f'Boxplot of {column}')
        
    else:
        # For categorical columns
        value_counts = df[column].value_counts().nlargest(20)
        if len(value_counts) > 10:
            plt.barh(value_counts.index, value_counts.values)
            plt.title(f'Top 20 Most Common Values in {column}')
        else:
            plt.pie(value_counts, labels=value_counts.index, autopct='%1.1f%%')
            plt.title(f'Distribution of {column}')
    
    plt.tight_layout()
    plt.xticks(rotation=rotation)
    
    # Save the main distribution plot
    safe_column_name = "".join([c if c.isalnum() else "_" for c in str(column)])
    output_path = os.path.join(output_dir, f'univariate_{safe_column_name}.png')
    plt.savefig(output_path, bbox_inches='tight', dpi=dpi)
    plt.close()
    
    # If target is provided, show distribution by target
    if target is not None and target in df.columns:
        plt.figure(figsize=figsize, dpi=dpi)
        
        if np.issubdtype(df[column].dtype, np.number):
            sns.histplot(
                data=df, 
                x=column, 
                hue=target,
                element='step',
                stat='density',
                common_norm=False,
                bins=bins
            )
            plt.title(f'Distribution of {column} by {target}')
        else:
            sns.countplot(
                data=df,
                x=column,
                hue=target
            )
            plt.xticks(rotation=rotation)
            plt.title(f'Count of {column} by {target}')
        
        plt.tight_layout()
        
        # Save the target distribution plot
        target_output_path = os.path.join(output_dir, f'univariate_{safe_column_name}_by_{target}.png')
        plt.savefig(target_output_path, bbox_inches='tight', dpi=dpi)
        plt.close()
        
        return {
            'main_plot': output_path,
            'target_plot': target_output_path
        }
    
    return {'main_plot': output_path}
