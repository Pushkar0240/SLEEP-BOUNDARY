"""
Phase 1: Document Extraction & Requirement Analysis
Extracts content from the project .pptx and .xlsx files to understand
the manual annotation protocol and available boundary labels.
"""
import os
import json
from pptx import Presentation
from openpyxl import load_workbook

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PPTX_PATH = os.path.join(BASE_DIR, "sleep online data project.pptx")
XLSX_PATH = os.path.join(BASE_DIR, "extraction of sleep wake transition window.xlsx")
OUTPUT_DIR = os.path.join(BASE_DIR, "phase1_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def extract_pptx(pptx_path):
    """Extract all text content from each slide of the PowerPoint."""
    prs = Presentation(pptx_path)
    slides_data = []
    
    for slide_num, slide in enumerate(prs.slides, 1):
        slide_info = {
            "slide_number": slide_num,
            "texts": [],
            "tables": [],
            "has_images": False
        }
        
        for shape in slide.shapes:
            # Extract text
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    text = paragraph.text.strip()
                    if text:
                        slide_info["texts"].append(text)
            
            # Extract tables
            if shape.has_table:
                table = shape.table
                table_data = []
                for row in table.rows:
                    row_data = [cell.text.strip() for cell in row.cells]
                    table_data.append(row_data)
                slide_info["tables"].append(table_data)
            
            # Check for images
            try:
                _ = shape.image
                slide_info["has_images"] = True
            except (AttributeError, ValueError):
                pass
        
        slides_data.append(slide_info)
    
    return slides_data


def extract_xlsx(xlsx_path):
    """Extract all data from the Excel workbook."""
    wb = load_workbook(xlsx_path, data_only=True)
    workbook_data = {}
    
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        sheet_data = {
            "dimensions": ws.dimensions,
            "max_row": ws.max_row,
            "max_col": ws.max_column,
            "headers": [],
            "rows": [],
            "summary": {}
        }
        
        # Read all rows
        all_rows = []
        for row in ws.iter_rows(values_only=True):
            all_rows.append([str(cell) if cell is not None else "" for cell in row])
        
        if all_rows:
            sheet_data["headers"] = all_rows[0]
            sheet_data["rows"] = all_rows[1:]
            sheet_data["summary"] = {
                "total_data_rows": len(all_rows) - 1,
                "columns": len(all_rows[0]),
                "column_names": all_rows[0]
            }
        
        workbook_data[sheet_name] = sheet_data
    
    return workbook_data


def main():
    print("=" * 70)
    print("PHASE 1: DOCUMENT EXTRACTION & REQUIREMENT ANALYSIS")
    print("=" * 70)
    
    # --- Extract PPTX ---
    print("\n[1/2] Extracting PowerPoint presentation...")
    print(f"      File: {PPTX_PATH}")
    
    if os.path.exists(PPTX_PATH):
        slides = extract_pptx(PPTX_PATH)
        
        print(f"      Total slides: {len(slides)}")
        print("\n" + "-" * 50)
        print("POWERPOINT CONTENT SUMMARY")
        print("-" * 50)
        
        for slide in slides:
            print(f"\n--- Slide {slide['slide_number']} ---")
            if slide["texts"]:
                for text in slide["texts"]:
                    print(f"  {text}")
            if slide["tables"]:
                print(f"  [TABLE with {len(slide['tables'])} table(s)]")
                for t_idx, table in enumerate(slide["tables"]):
                    print(f"    Table {t_idx + 1}: {len(table)} rows x {len(table[0]) if table else 0} cols")
                    for row in table[:5]:  # Print first 5 rows
                        print(f"      {row}")
                    if len(table) > 5:
                        print(f"      ... and {len(table) - 5} more rows")
            if slide["has_images"]:
                print("  [HAS IMAGE(S)]")
        
        # Save full extraction
        with open(os.path.join(OUTPUT_DIR, "pptx_extraction.json"), "w", encoding="utf-8") as f:
            json.dump(slides, f, indent=2, ensure_ascii=False)
        print(f"\n  Full extraction saved to: phase1_output/pptx_extraction.json")
    else:
        print(f"  ERROR: File not found at {PPTX_PATH}")
    
    # --- Extract XLSX ---
    print("\n\n[2/2] Extracting Excel workbook...")
    print(f"      File: {XLSX_PATH}")
    
    if os.path.exists(XLSX_PATH):
        workbook = extract_xlsx(XLSX_PATH)
        
        print(f"      Sheets found: {list(workbook.keys())}")
        print("\n" + "-" * 50)
        print("EXCEL CONTENT SUMMARY")
        print("-" * 50)
        
        for sheet_name, sheet_data in workbook.items():
            print(f"\n--- Sheet: '{sheet_name}' ---")
            print(f"  Dimensions: {sheet_data['dimensions']}")
            print(f"  Rows: {sheet_data['summary']['total_data_rows']} data rows")
            print(f"  Columns ({sheet_data['summary']['columns']}): {sheet_data['summary']['column_names']}")
            
            print("\n  First 10 rows of data:")
            if sheet_data["headers"]:
                print(f"  HEADERS: {sheet_data['headers']}")
            for i, row in enumerate(sheet_data["rows"][:10]):
                print(f"  Row {i+1}: {row}")
            if len(sheet_data["rows"]) > 10:
                print(f"  ... and {len(sheet_data['rows']) - 10} more rows")
        
        # Save full extraction
        with open(os.path.join(OUTPUT_DIR, "xlsx_extraction.json"), "w", encoding="utf-8") as f:
            json.dump(workbook, f, indent=2, ensure_ascii=False)
        print(f"\n  Full extraction saved to: phase1_output/xlsx_extraction.json")
    else:
        print(f"  ERROR: File not found at {XLSX_PATH}")
    
    print("\n" + "=" * 70)
    print("PHASE 1 COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
