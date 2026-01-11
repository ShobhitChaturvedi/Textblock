# Problem Statement: Semantic Annual Report Labeling System

## 1. Context & Objective
I am a Data Analyst processing searchable PDF annual reports (5 to 1,000+ pages). Currently, I manually read these to identify 14 key business topics (e.g., ESG, Strategy, Risk). I have an Excel sheet with pre-parsed text and page numbers, but I want to automate the labeling process using a cost-effective, local-first approach.

## 2. Technical Stack Requirements
- **Language:** Python
- **PDF Parsing:** `PyMuPDF` (for layout-aware heading detection).
- **Configuration:** `YAML` (for keywords/synonyms).
- **Model:** Zero-Shot Classifier (MIT Licensed, e.g., HuggingFace `facebook/bart-large-mnli` or similar). 
- **Goal:** Use local models to avoid high API costs.

## 3. The Workflow (Step-by-Step)
### Step 1: Layout-Aware Pre-Processing
- Parse the PDF using PyMuPDF.
- Detect "Natural Sections" by identifying headings (using font weight/size).
- **Filtering:** Search for synonyms defined in `keywords.yaml`. 
- **Extraction:** When a synonym is found, extract the content from the **start of its current heading** to the **start of the next heading**. This should reduce a 1,000-page file to ~50 pages of relevant context.

### Step 2: Zero-Shot Semantic Validation
- For each extracted context block, run it through the Zero-Shot Classifier.
- **Labels:** Use the 14 `canonical` names from the YAML.
- **Verification:** If the confidence score is high (e.g., >0.8), mark it as a "True Match." This eliminates false positives (like keywords found in the Index or Footers).

### Step 3: Structured Output
- Generate a `results.json` containing:
    - `text_block` (the canonical topic)
    - `synonym_found`
    - `page_number`
    - `full_content` (the extracted heading-to-heading block)
    - `confidence_score`

## 4. Success Criteria for Antigravity Agent
1. The code must be modular (separate parser, classifier, and main script).
2. It must handle multi-column PDF layouts without mixing text from different columns.
3. The final JSON output must be ready for manual verification or direct Excel integration.