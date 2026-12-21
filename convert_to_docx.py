import pypandoc
import os
import re

def convert_md_to_docx(input_file, output_file):
    print(f"Reading {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        content = f.read()

    # Replace absolute file:/// image paths with local assets/ paths.
    print("Updating image paths...")
    
    pattern = r'file:///[^\s)]+/([a-zA-Z0-9_-]+\.png)'
    
    def replace_path(match):
        filename = match.group(1)
        return f'assets/{filename}'

    updated_content = re.sub(pattern, replace_path, content)

    # Write temporary file for pandoc
    temp_md = 'temp_report.md'
    with open(temp_md, 'w', encoding='utf-8') as f:
        f.write(updated_content)

    print(f"Converting to {output_file}...")
    try:
        pypandoc.convert_file(temp_md, 'docx', outputfile=output_file)
        print("Conversion successful!")
    except Exception as e:
        print(f"Error during conversion: {e}")
    finally:
        if os.path.exists(temp_md):
            os.remove(temp_md)

if __name__ == "__main__":
    convert_md_to_docx('PROJECT_REPORT.md', 'PROJECT_REPORT_V9_FINAL.docx')
