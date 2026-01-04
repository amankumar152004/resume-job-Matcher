try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    from pdf2image import convert_from_path
except ImportError:
    convert_from_path = None


def _missing_pkg_msg(pkg_name: str) -> str:
    return f"Missing required Python package '{pkg_name}'.\nInstall it with: python -m pip install {pkg_name}"


def extract_text_from_pdf(pdf_path: str) -> str:
    if pdfplumber is None:
        raise RuntimeError(
            _missing_pkg_msg("pdfplumber")
            + "\nOn Windows also install Poppler and add its 'bin' folder to PATH:\n"
            "https://github.com/oschwartz10612/poppler-windows/releases"
        )

    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception:
        pass

    if len(text.strip()) < 50:
        if convert_from_path is None or pytesseract is None:
            raise RuntimeError(
                "OCR fallback requires 'pdf2image' and 'pytesseract' packages and system binaries.\n"
                "Install Python packages: python -m pip install pdf2image pytesseract pillow\n"
                "On Windows install Poppler (for pdf2image) and Tesseract OCR and add them to PATH:\n"
                "Poppler: https://github.com/oschwartz10612/poppler-windows/releases\n"
                "Tesseract: https://github.com/tesseract-ocr/tesseract#windows"
            )

        pages = convert_from_path(pdf_path)
        for page in pages:
            text += pytesseract.image_to_string(page)

    return text
