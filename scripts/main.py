import pandas as pd
from typing import Dict, List, Optional
from transform_functions import (
    transform_free_text,
    transform_multiple_choice_multiple_cells,
    transform_multiple_choice_single_cell,
    transform_open_number,
    transform_rank
)


if __name__ == "__main__":
    # Main execution block for data transformation pipeline
    
    # ============================================================================
    # STEP 1: Load and prepare raw data
    # ============================================================================
    
    # Load raw survey response data from CSV file
    # Use utf-8-sig encoding to handle UTF-8 with BOM and fallback to latin-1 if needed
    try:
        raw_df = pd.read_csv('.data/anonamised_raw_responses.csv', encoding='utf-8-sig')
    except UnicodeDecodeError:
        raw_df = pd.read_csv('.data/anonamised_raw_responses.csv', encoding='latin-1')

    # Filter to only keep rows where 'Response Type' equals 'completed'
    raw_df = raw_df[raw_df['Response Type'] == 'completed']

    # Extract 'Survey Year' column if it exists (before removing metadata columns)
    survey_year_col = None
    if 'Survey Year' in raw_df.columns:
        survey_year_col = raw_df['Survey Year'].copy()

    # Remove metadata columns (last 7 columns contain survey metadata, not responses)
    raw_df = raw_df.iloc[:, :-7]
    
    # Optional: Save raw data without metadata for reference
    # raw_df.to_csv('.outputs/raw_responses.csv', index=False)

    # Fix common misencodings
    replacements = {'‚Äôt': "’t", '‚Äì': "–", 'Äô': "’"}
    for col in raw_df.select_dtypes(include=['object']).columns:
        raw_df[col] = raw_df[col].replace(replacements, regex=True)

    # ============================================================================
    # STEP 2: Initialise output DataFrame with identifier columns
    # ============================================================================
    
    # Create initial DataFrame with ID, Name, and Organisation columns
    # These will be preserved throughout the transformation process
    initialised_df = raw_df.iloc[:, 0:3].copy()
    
    # Add 'Survey Year' column if it exists
    if survey_year_col is not None:
        initialised_df['Survey Year'] = survey_year_col

    # ============================================================================
    # STEP 3: Load metadata and transform questions
    # ============================================================================

    # Load metadata CSV with UTF-8 encoding handling
    try:
        metadata_df = pd.read_csv('.data/metadata.csv', encoding='utf-8-sig')
    except UnicodeDecodeError:
        metadata_df = pd.read_csv('.data/metadata.csv', encoding='latin-1')
    
    # List to store all transformed DataFrames (will be concatenated at the end)
    transformed_dfs_list: List[pd.DataFrame] = [initialised_df]
    
    # Process each question defined in the metadata
    for idx, row in metadata_df.iterrows():
        # Extract metadata for current question
        col_name = row['question_title']
        question_style = row['question_style']
        first_col = row['first_column_number']
        final_col = row['final_column_number']

        
        # Skip rows with missing essential metadata
        if pd.isna(question_style) or pd.isna(first_col):
            continue
        
        # Convert column numbers to integers, handling empty strings and NaN values
        try:
            first_col = int(first_col) if first_col != '' else None
            final_col = int(final_col) if final_col != '' and pd.notna(final_col) else None
        except (ValueError, TypeError):
            # Skip this question if column numbers can't be converted to integers
            continue
        
        # Initialise transformed DataFrame as None (will be set based on question style)
        transformed_df = None
        
        # Apply appropriate transformation function based on question style
        if question_style == 'multiple_choice_multiple_cells':
            transformed_series = transform_multiple_choice_multiple_cells(raw_df, first_col, final_col)
            transformed_df = pd.DataFrame(transformed_series)
            transformed_df.columns = [col_name]
 
        elif question_style == 'multiple_choice_single_cell':
            transformed_series = transform_multiple_choice_single_cell(raw_df, first_col)
            transformed_df = pd.DataFrame(transformed_series)
            transformed_df.columns = [col_name]
            
        elif question_style == 'rank':
            transformed_df = transform_rank(raw_df, first_col)
            transformed_df.columns = [col_name]
            
        elif question_style == 'open_number':
            transformed_df = transform_open_number(raw_df, first_col)
            transformed_df.columns = [col_name]

        elif question_style == 'free_text':
            transformed_df = transform_free_text(raw_df, first_col)
            transformed_df.columns = [col_name]
        
        # Append transformed DataFrame to list if transformation was successful
        if transformed_df is not None:
            transformed_dfs_list.append(transformed_df)

    # ============================================================================
    # STEP 4: Combine all transformed DataFrames and handle missing data
    # ============================================================================
    
    # Concatenate all transformed columns horizontally (axis=1)
    transformed_data_df = pd.concat(transformed_dfs_list, axis=1)

    # Standardise missing data representation
    # Replace all NaN values with explicit "No response" string for consistency
    transformed_data_df = transformed_data_df.fillna("No response")
    # Replace empty lists with 'No response' for all columns
    for col in transformed_data_df.columns:
        transformed_data_df[col] = transformed_data_df[col].apply(
            lambda x: "No response" if isinstance(x, list) and len(x) == 0 else x
        )
    
    # ============================================================================
    # STEP 5: Export processed data
    # ============================================================================
    
    # Save transformed and cleaned data to CSV file
    # Use utf-8-sig encoding to ensure compatibility
    transformed_data_df.to_csv('.outputs/processed_responses.csv', index=False, encoding='utf-8-sig')

   

    
