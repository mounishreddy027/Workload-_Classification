import os
import pandas as pd

# --- 1. Set the path to your data ---
DATA_FOLDER = 'data'

print(f"--- Looking inside folder: '{DATA_FOLDER}' ---")

try:
    # --- 2. List the first 5 files ---
    all_files = [f for f in os.listdir(DATA_FOLDER) if f.endswith('.txt')]

    if not all_files:
        print(f"ERROR: No .txt files were found in the '{DATA_FOLDER}' folder.")
        print("Please check the folder name and make sure your files are inside.")
    else:
        print(f"Found {len(all_files)} total .txt files. Showing first 5:")
        for filename in all_files[:5]:
            print(f" - {filename}")

        # --- 3. Try to load the VERY FIRST file ---
        first_file_path = os.path.join(DATA_FOLDER, all_files[0])
        print(f"\n--- Reading first file: '{all_files[0]}' ---")

        # We use read_csv, which works for .txt files too.
        # 'sep' is a guess: '\s+' means 'any whitespace' (tabs or spaces)
        # If your file uses commas, this will look strange, which is OK!
        try:
            # Try loading with whitespace delimiter first
            df = pd.read_csv(first_file_path, sep=r'\s+', header=None)
        except pd.errors.ParserError:
            # If that fails, try with a comma delimiter
            print("Whitespace delimiter failed, trying comma...")
            df = pd.read_csv(first_file_path, sep=',', header=None)

        # --- 4. Print results ---
        print("\n--- File Head (first 5 rows) ---")
        print(df.head())

        print("\n--- File Shape (rows, columns) ---")
        print(f"This file has {df.shape[0]} rows and {df.shape[1]} columns (channels).")

        print("\nSUCCESS! Please copy all the text from this terminal and paste it in our chat.")

except FileNotFoundError:
    print(f"ERROR: The folder '{DATA_FOLDER}' was not found.")
    print("Please make sure your 'data' folder is in the same directory as this script.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")