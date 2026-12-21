import pypandoc
import os
import re

def convert_slides_to_docx(input_file, output_file):
    print(f"Reading {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        content = f.read()

    # Replace absolute file:/// paths with local assets/ paths if any
    print("Updating image paths...")
    pattern = r'file:///[^\s)]+/([a-zA-Z0-9_-]+\.(png|webp))'
    
    def replace_path(match):
        filename = match.group(1)
        # Check if assets folder exists
        if not os.path.exists('assets'):
            os.makedirs('assets')
        return f'assets/{filename}'

    updated_content = re.sub(pattern, replace_path, content)

    # Write temporary file for pandoc
    temp_md = 'temp_slides.md'
    with open(temp_md, 'w', encoding='utf-8') as f:
        f.write(updated_content)

    print(f"Converting to {output_file}...")
    try:
        # Use pypandoc to convert
        # We can add extra args if needed, e.g., --reference-doc if there was a template
        pypandoc.convert_file(temp_md, 'docx', outputfile=output_file)
        print("Conversion successful!")
    except Exception as e:
        print(f"Error during conversion: {e}")
    finally:
        if os.path.exists(temp_md):
            os.remove(temp_md)

if __name__ == "__main__":
    convert_slides_to_docx('SLIDES.md', 'PRESENTATION_SLIDES.docx')
