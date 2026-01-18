# TextBlock - Semantic Annual Report Labeling System

**Automated extraction and classification of business topics from PDF annual reports using AI-powered semantic analysis.**

## Overview

TextBlock is a Python-based tool designed to automate the analysis of annual reports and business documents. It intelligently extracts and classifies content into 14 key business topics (e.g., ESG, Strategy, Risk Management) using a hybrid approach combining keyword matching with AI-powered semantic validation.

### Key Features

- **Layout-Aware PDF Parsing**: Detects headings and natural sections using PyMuPDF
- **Hybrid Classification**: Combines few-shot learning, zero-shot classification, and keyword matching
- **Batch Processing**: Process multiple PDF files in parallel
- **Multi-Language Support**: Works with multilingual documents
- **Configurable**: Easy-to-edit YAML configuration for keywords and examples
- **High Accuracy**: Eliminates false positives through semantic validation

## Installation

### Prerequisites

- Python 3.8 or higher
- 4GB+ RAM (8GB+ recommended for large PDFs)
- GPU recommended for faster processing (optional)

### Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/ShobhitChaturvedi/Textblock.git
   cd Textblock
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - Windows:
     ```cmd
     venv\Scripts\activate
     ```
   - Linux/Mac:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Batch Processing (Recommended)

Process multiple PDF files from a folder:

```bash
python main.py --input-folder path/to/pdfs --output-folder path/to/output
```

**Options**:
- `--classifier-mode` or `-m`: Choose classifier mode (`hybrid`, `few_shot`, `zero_shot`)
- `--confidence-threshold` or `-c`: Set minimum confidence threshold (default: 0.35)
- `--workers` or `-w`: Number of parallel workers (default: 1, use -1 for auto)
- `--no-classifier`: Disable semantic validation (keyword-only mode)

**Example**:
```bash
python main.py -i ./data/pdfs -o ./data/output -m hybrid -c 0.35 -w 4
```

### Single File Processing

If you place a PDF file named `wipo_pub_rn2021_18e.pdf` in the project root:

```bash
python main.py
```

Output will be saved to `results.json` in the project root.

### Output Format

Results are saved as JSON files with the following structure:

```json
{
  "metadata": {
    "pdf_file": "example.pdf",
    "total_headings": 150,
    "total_matches": 45,
    "valid_matches": 38,
    "confidence_threshold": 0.35
  },
  "results": [
    {
      "text_block": "esg",
      "synonym_found": "Environmental Sustainability",
      "page_number": 12,
      "heading_text": "Environmental, Social and Governance",
      "full_content": "Our commitment to sustainability...",
      "confidence_score": 0.92,
      "is_valid": true
    }
  ]
}
```

## Configuration

### Keywords Configuration (`keywords.yaml`)

Define the 14 business topics and their synonyms:

```yaml
- canonical: "esg"
  synonyms:
    - "environmental social governance"
    - "sustainability"
    - "ESG"
```

### Examples Configuration (`examples.yaml`)

Provide training examples for few-shot classification:

```yaml
examples:
  - text: "Our environmental initiatives focus on reducing carbon emissions..."
    label: "esg"
  - text: "The company's strategic priorities for 2024 include..."
    label: "strategy"
```

## Project Structure

```
textblock/
├── main.py                 # Main pipeline orchestrator
├── requirements.txt        # Python dependencies
├── keywords.yaml          # Topic keywords and synonyms
├── examples.yaml          # Training examples for few-shot learning
├── src/
│   ├── parser/           # PDF parsing and heading detection
│   │   └── pdf_parser.py
│   ├── matcher/          # Keyword matching engine
│   │   └── __init__.py
│   └── classifier/       # AI classification models
│       ├── zero_shot.py  # Zero-shot classifier
│       ├── few_shot.py   # Few-shot classifier
│       └── hybrid.py     # Hybrid classifier
├── output/               # Generated output files
└── tests/                # Unit tests
```

## Technical Approach

### 1. Layout-Aware Pre-Processing
- Parse PDFs using PyMuPDF with layout preservation
- Detect natural sections by identifying headings (font weight/size)
- Extract content from heading-to-heading boundaries

### 2. Keyword Matching
- Search for topic synonyms defined in `keywords.yaml`
- Match in both headings and content
- Reduce a 1,000-page document to ~50 pages of relevant context

### 3. Semantic Validation
- **Hybrid Mode** (default): Combines few-shot and zero-shot for best accuracy
- **Few-Shot Mode**: Uses example-based learning with sentence embeddings
- **Zero-Shot Mode**: Uses pre-trained transformers without examples
- Eliminates false positives (e.g., keywords in table of contents)

### 4. Structured Output
Generate JSON with extracted sections, confidence scores, and metadata

## Dependencies

- **PyMuPDF** (≥1.23.0): PDF parsing with layout awareness
- **transformers** (≥4.35.0): HuggingFace zero-shot classification
- **sentence-transformers** (≥2.2.0): Few-shot embeddings and cross-encoder
- **numpy** (≥1.24.0): Numerical operations
- **torch** (≥2.0.0): PyTorch backend
- **PyYAML** (≥6.0): Configuration file parsing

## Performance

- **Single PDF** (100 pages): ~30-60 seconds
- **Large PDF** (1000+ pages): ~3-5 minutes
- **Batch Processing**: Scales linearly with parallel workers

## Troubleshooting

### Out of Memory Errors
- Reduce the number of parallel workers (`--workers 1`)
- Use CPU-only mode (uninstall CUDA PyTorch)
- Process smaller batches

### Low Classification Accuracy
- Adjust confidence threshold (`--confidence-threshold 0.4`)
- Add more examples to `examples.yaml`
- Refine keywords in `keywords.yaml`

### PDF Parsing Issues
- Ensure PDFs are searchable (not scanned images)
- Check for proper text encoding

## License

This project is open-source. Please check the repository for license details.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Author

**Shobhit Chaturvedi**
- GitHub: [@ShobhitChaturvedi](https://github.com/ShobhitChaturvedi)

## Acknowledgments

Built with:
- HuggingFace Transformers
- PyMuPDF (fitz)
- Sentence Transformers