#!/usr/bin/env python3
"""
Script to extract all image figures from Jupyter notebooks and save them as PNG files.
Organizes figures into separate folders per notebook with descriptive names.
"""

import json
import base64
import os
import re
from pathlib import Path
from PIL import Image
import io

# Define the notebooks and their output folder names
notebooks_config = {
    "/media/tinux/Volume-1/Research/results/densenet169.ipynb": "densenet169",
    "/media/tinux/Volume-1/Research/results/clip-training.ipynb": "clip",
    "/media/tinux/Volume-1/Research/results/efficientnet_b4.ipynb": "efficientnet_b4",
    "/media/tinux/Volume-1/Research/results/own-vlm.ipynb": "own_vlm",
    "/media/tinux/Volume-1/Research/results/pubmed-training.ipynb": "pubmed",
}

base_output_dir = Path("/media/tinux/Volume-1/Research/results/figures")

def get_figure_name(cell_source, cell_idx, fig_idx):
    """Determine descriptive figure name based on cell source code with priority matching."""
    source_text = ''.join(cell_source) if isinstance(cell_source, list) else cell_source
    source_lower = source_text.lower()
    
    # Priority-ordered matching rules
    # Check for specific figure types (most specific first)
    
    # Training-related
    if 'train_loss' in source_lower or 'train_acc' in source_lower or 'val_loss' in source_lower:
        if 'axes' in source_lower and 'subplot' in source_lower:
            return "training_curves"
    
    # Test evaluation confusion matrix (heatmap with sns)
    if 'sns.heatmap' in source_lower and 'cm' in source_lower:
        if 'test set' in source_lower or 'test_' in source_lower:
            return "test_confusion_matrix"
        return "confusion_matrix"
    
    # ROC and PR curves
    if 'roc_curve' in source_lower or 'precision_recall_curve' in source_lower:
        return "roc_pr_curves"
    
    # Threshold analysis
    if 'threshold' in source_lower and ('melanoma_recall' in source_lower or 'sensitivity' in source_lower):
        return "threshold_analysis"
    
    # Per-class analysis (boxplots and bar charts)
    if 'per_class' in source_lower or 'per-class' in source_lower:
        return "per_class_analysis"
    if 'boxplot' in source_lower and 'class' in source_lower and 'confidence' in source_lower:
        return "per_class_analysis"
    
    # UMAP
    if 'umap' in source_lower:
        return "umap_embeddings"
    
    # t-SNE
    if 'tsne' in source_lower or 't-sne' in source_lower:
        return "tsne_embeddings"
    
    # Reliability/Calibration diagrams
    if 'calibration_curve' in source_lower or 'reliability' in source_lower:
        return "reliability_calibration"
    
    # MC Dropout / Epistemic uncertainty
    if 'mc_dropout' in source_lower or 'mc dropout' in source_lower or 'epistemic' in source_lower:
        return "mc_dropout_uncertainty"
    
    # Aleatoric/Heteroscedastic uncertainty
    if 'severity_stds' in source_lower or 'aleatoric' in source_lower:
        if 'uncertainty' in source_lower:
            return "aleatoric_uncertainty"
    
    # Severity analysis
    if 'severity_means' in source_lower and 'severity_stds' in source_lower:
        return "severity_uncertainty_analysis"
    
    # Default based on plot type detection
    if 'confusion' in source_lower:
        return "confusion_matrix"
    if 'boxplot' in source_lower:
        return "boxplot_analysis"
    if 'scatter' in source_lower:
        return "scatter_plot"
    if 'histogram' in source_lower or '.hist' in source_lower:
        return "histogram"
    
    # Default naming
    return f"figure_cell{cell_idx}"

def extract_images_from_notebook(notebook_path, output_folder):
    """Extract all PNG images from a notebook and save them to a specific folder."""
    notebook_name = Path(notebook_path).stem
    
    # Create output folder for this notebook
    output_dir = base_output_dir / output_folder
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Clear existing files in the folder
    for existing_file in output_dir.glob("*.png"):
        existing_file.unlink()
    
    with open(notebook_path, 'r', encoding='utf-8') as f:
        notebook = json.load(f)
    
    cells = notebook.get('cells', [])
    image_count = 0
    figure_names_used = {}
    
    for cell_idx, cell in enumerate(cells, 1):
        if cell.get('cell_type') != 'code':
            continue
            
        outputs = cell.get('outputs', [])
        cell_source = cell.get('source', '')
        
        for output_idx, output in enumerate(outputs):
            # Check for display_data or execute_result outputs with image/png
            data = output.get('data', {})
            
            if 'image/png' in data:
                image_count += 1
                image_data = data['image/png']
                
                # Handle both string and list formats
                if isinstance(image_data, list):
                    image_data = ''.join(image_data)
                
                # Decode base64 and validate
                try:
                    image_bytes = base64.b64decode(image_data)
                    
                    # Validate image using PIL
                    img = Image.open(io.BytesIO(image_bytes))
                    img.verify()  # Verify it's a valid image
                    
                    # Get figure name
                    base_name = get_figure_name(cell_source, cell_idx, output_idx)
                    
                    # Handle duplicate names - prefix with folder name
                    if base_name in figure_names_used:
                        figure_names_used[base_name] += 1
                        filename = f"{output_folder}_{base_name}_{figure_names_used[base_name]}.png"
                    else:
                        figure_names_used[base_name] = 1
                        filename = f"{output_folder}_{base_name}.png"
                    
                    filepath = output_dir / filename
                    
                    with open(filepath, 'wb') as img_file:
                        img_file.write(image_bytes)
                    
                    # Get image dimensions for validation report
                    img = Image.open(io.BytesIO(image_bytes))
                    width, height = img.size
                    file_size_kb = len(image_bytes) / 1024
                    
                    print(f"  ✓ {filename:<45} ({width}x{height}, {file_size_kb:.1f} KB)")
                    
                except Exception as e:
                    print(f"  ✗ Error in cell {cell_idx}: {e}")
    
    return image_count

# Process all notebooks
print("=" * 75)
print("EXTRACTING FIGURES FROM NOTEBOOKS")
print("=" * 75)

total_images = 0
for notebook_path, folder_name in notebooks_config.items():
    print(f"\n📁 {folder_name}/")
    print("-" * 60)
    
    if os.path.exists(notebook_path):
        count = extract_images_from_notebook(notebook_path, folder_name)
        total_images += count
        print(f"\n  Total: {count} figures extracted")
    else:
        print(f"  ⚠ Notebook not found: {notebook_path}")

print(f"\n{'=' * 75}")
print(f"✅ SUMMARY: {total_images} total figures extracted")
print(f"📂 Output directory: {base_output_dir}")
print("=" * 75)

# List all created folders and their contents
print("\n📊 FIGURE SUMMARY BY MODEL:")
for folder_name in notebooks_config.values():
    folder_path = base_output_dir / folder_name
    if folder_path.exists():
        files = list(folder_path.glob("*.png"))
        print(f"\n  {folder_name}/ ({len(files)} figures)")
        for f in sorted(files):
            print(f"    - {f.name}")
