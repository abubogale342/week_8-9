import pandas as pd

def map_ip_to_country(fraud_df, ip_df, ip_col='ip_address'):
    """
    Map IP addresses to countries using the IP address ranges.
    
    Parameters:
    -----------
    fraud_df : pandas DataFrame
        The fraud data with IP addresses
    ip_df : pandas DataFrame
        The IP address to country mapping
    ip_col : str, optional
        Name of the IP address column in fraud_df
        
    Returns:
    --------
    pandas DataFrame
        Merged dataframe with country information
    """
    # Convert IP addresses to float for comparison
    fraud_df[ip_col] = pd.to_numeric(fraud_df[ip_col], errors='coerce')
    
    # Initialize an empty list to store the results
    countries = []
    
    # For each IP in the fraud data
    for ip in fraud_df[ip_col]:
        # Find the country where the IP falls in the range
        country = ip_df[
            (ip >= ip_df['lower_bound_ip_address']) & 
            (ip <= ip_df['upper_bound_ip_address'])
        ]['country']
        
        # If we found a match, take the first one; otherwise, use None
        countries.append(country.iloc[0] if not country.empty else None)
    
    # Add the country information to the fraud data
    fraud_df['country'] = countries
    
    return fraud_df
