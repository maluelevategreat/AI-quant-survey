import pandas as pd


def transform_multiple_choice_multiple_cells(
    df: pd.DataFrame, 
    first_column: int, 
    last_column: int
) -> pd.Series:
    """Transform multiple-choice questions with multiple columns into a single list column.
    
    For multiple-choice questions where each option is stored in a separate column,
    this function extracts all non-NaN values across the specified columns for each row
    and combines them into a single list. This is used for questions where respondents
    could select multiple options, with each option stored in its own column.
    
    Args:
        df: DataFrame containing the raw survey response data.
        first_column: Zero-based index of the first column in the range (inclusive).
        last_column: Zero-based index of the last column in the range (inclusive).
    
    Returns:
        Series where each element is a list of non-NaN values. Each row's list
        contains all selected options from the specified column range.
    
    Raises:
        TypeError: If df is not a DataFrame, or if column indices are not integers.
        ValueError: If column indices are negative or first_column > last_column.
        IndexError: If last_column is out of range for the DataFrame.

    """
    # Basic validation
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame for 'df'.")
    if not isinstance(first_column, int) or not isinstance(last_column, int):
        raise TypeError("'first_column' and 'last_column' must be integers (zero-based indices).")
    if first_column < 0 or last_column < 0:
        raise ValueError("Column indices must be non-negative.")
    if first_column > last_column:
        raise ValueError("'first_column' must be less than or equal to 'last_column'.")
    if last_column >= df.shape[1]:
        raise IndexError("'last_column' is out of range for the given DataFrame.")

    # Select the specified columns from the DataFrame
    subset_df = df.iloc[:, first_column:(last_column+1)]

    # Process each row: extract non-NaN values and combine into a list
    result_list = []
    for _, row in subset_df.iterrows():
        # Filter out NaN values and convert remaining values to a list
        non_null_values = row.dropna().tolist()
        result_list.append(non_null_values)
    
    # Return as a Series with the original DataFrame's index to preserve alignment
    return pd.Series(result_list, index=df.index) 



def transform_multiple_choice_single_cell(df: pd.DataFrame, column: int) -> pd.Series:
    """Transform a multiple-choice column with comma-separated selections into lists.
    
    For multiple-choice questions where all selected options are stored in a single
    cell as comma-separated values, this function splits each cell's content by
    commas and converts it into a list of strings. This preserves the multiple
    selections as a structured list format.
    
    Args:
        df: DataFrame containing the raw survey response data.
        column: Zero-based index of the column containing comma-separated selections.
    
    Returns:
        Series where each element is a list of strings representing the selected
        options. NaN values in the input remain as NaN in the output.
    
    Raises:
        TypeError: If df is not a DataFrame or column is not an integer.
        IndexError: If column index is out of range for the DataFrame.
    
    Notes:
        - NaN values remain as NaN in the output (not converted to empty lists).
        - Empty strings are split into lists containing a single empty string [''].
        - The function assumes comma-separated values; other delimiters are not supported.
        - Use this for questions where multiple selections are stored in one cell,
          as opposed to transform_multiple_choice_multiple_cells() for separate columns.

    """
    # Basic validation
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame for 'df'.")
    if not isinstance(column, int):
        raise TypeError("'column' must be an integer (zero-based index).")
    if column < 0 or column >= df.shape[1]:
        raise IndexError("'column' is out of range for the given DataFrame.")
    
    # Extract the specified column from the DataFrame
    column_df = df.iloc[:, column]
    
    # Split comma-separated strings into lists
    # Note: str.split() preserves NaN values and handles empty strings appropriately
    column_df = column_df.str.split(",")
    
    return column_df

def transform_rank(df: pd.DataFrame, column: int) -> pd.Series:
    """Transform a ranking column from comma-separated strings into ordered lists.
    
    For ranking questions where respondents rank items in order, this function
    splits comma-separated values and preserves the ranking order. The first item
    in the resulting list (index 0) represents the highest-ranked item.
    
    Args:
        df: DataFrame containing the raw survey response data.
        column: Zero-based index of the column containing comma-separated rankings.
    
    Returns:
        Series where each element is a list of strings representing the ranked items
        in order (highest rank first). NaN values remain as NaN.
    
    Raises:
        TypeError: If df is not a DataFrame or column is not an integer.
        IndexError: If column index is out of range for the DataFrame.
    
    Notes:
        - The ranking order is preserved: index 0 = highest rank.
        - NaN values remain as NaN in the output.
        - Empty strings are split into lists containing a single empty string [''].
        - The function assumes comma-separated values; other delimiters are not supported.
    """
    # Basic validation
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame for 'df'.")
    if not isinstance(column, int):
        raise TypeError("'column' must be an integer (zero-based index).")
    if column < 0 or column >= df.shape[1]:
        raise IndexError("'column' is out of range for the given DataFrame.")
    
    # Extract the specified column from the DataFrame
    column_df = df.iloc[:, column]
    
    # Split comma-separated strings into lists, preserving ranking order
    # Note: str.split() preserves NaN values and handles empty strings appropriately
    column_df = column_df.str.split(",")
    
    return column_df

def transform_open_number(df: pd.DataFrame, column: int) -> pd.Series:
    """Extract and validate a numeric column from the DataFrame.
    
    For open-ended numeric questions (e.g., spending amounts, counts), this function
    extracts the specified column and ensures it contains numeric data. The column
    is returned as a Series with float dtype to handle mixed integer/float values.
    
    Args:
        df: DataFrame containing the raw survey response data.
        column: Zero-based index of the numeric column to extract.
    
    Returns:
        Series containing numeric values (float dtype). NaN values are preserved;
        downstream code should decide how to handle missing numeric responses.
    
    Raises:
        TypeError: If df is not a DataFrame, column is not an integer, or column
                   is not numeric.
        IndexError: If column index is out of range for the DataFrame.
        ValueError: If the selected column is not numeric.
    
    Notes:
        - The column is validated to ensure it contains numeric data before returning.
        - Float dtype is used to accommodate both integers and decimal values.
    """
    # Basic validation
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame for 'df'.")
    if not isinstance(column, int):
        raise TypeError("'column' must be an integer (zero-based index).")
    if column < 0 or column >= df.shape[1]:
        raise IndexError("'column' is out of range for the given DataFrame.")

    # Extract the specified column from the DataFrame
    column_df = df.iloc[:, column]

    # Validate that the column contains numeric data
    if not pd.api.types.is_numeric_dtype(column_df):
        raise ValueError(
            f"Selected column (index {column}) is not numeric. "
            "Please select a column containing numeric data."
        )

    return column_df

def transform_free_text(df: pd.DataFrame, column: int) -> pd.Series:
    """Extract a free-text column from the DataFrame.
    
    For open-ended text questions (e.g., comments, additional information), this
    function extracts the specified column and returns it as a Series. The text
    responses are preserved as-is, with missing entries remaining as NaN.
    
    Args:
        df: DataFrame containing the raw survey response data.
        column: Zero-based index of the text column to extract.
    
    Returns:
        Series containing text responses. Missing entries remain as NaN.
        Note: Consider converting NaN to empty strings if needed for consistency.
    
    Raises:
        TypeError: If df is not a DataFrame or column is not an integer.
        IndexError: If column index is out of range for the DataFrame.
    
    Notes:
        - NaN values remain as NaN in the output. If empty strings are preferred
          for missing text responses, apply fillna('') after calling this function.
        - The column is returned without any text processing or transformation.
        - Use this for any free-text responses that don't require special formatting.
    """
    # Basic validation
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame for 'df'.")
    if not isinstance(column, int):
        raise TypeError("'column' must be an integer (zero-based index).")
    if column < 0 or column >= df.shape[1]:
        raise IndexError("'column' is out of range for the given DataFrame.")

    # Extract the specified column from the DataFrame
    column_df = df.iloc[:, column]
    return column_df