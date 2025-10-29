import arff
import pandas as pd
import os

# Folder containing your ARFF files
arff_folder = r"C:\Users\acer\OneDrive\Desktop\Nielit\project\data\NSL-KDD"

# Loop through all .arff files in the folder
for file in os.listdir(arff_folder):
    if file.endswith(".arff"):
        arff_file = os.path.join(arff_folder, file)
        print(f"Converting: {arff_file}")

        # Load ARFF
        with open(arff_file, 'r') as f:
            dataset = arff.load(f)

        # Convert to DataFrame
        df = pd.DataFrame(dataset['data'], columns=[attr[0] for attr in dataset['attributes']])

        # Save to Excel
        excel_file = arff_file.replace(".arff", ".xlsx")
        df.to_excel(excel_file, index=False)

        print(f"✅ Saved: {excel_file}  (Rows: {df.shape[0]}, Columns: {df.shape[1]})\n")

print("🎉 All ARFF files converted to Excel!")
