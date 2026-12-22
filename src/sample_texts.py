"""Built-in sample Devanagari/Hindi manuscript texts for testing RAG without OCR."""

from __future__ import annotations

from typing import Dict

from src.config import SAMPLE_DATA_DIR

DEFAULT_SAMPLE_FILE = SAMPLE_DATA_DIR / "sample_manuscript.txt"

SAMPLE_MANUSCRIPTS: Dict[str, str] = {
    "ज्ञान-संधि नमूना पांडुलिपि (Hindi Folio)": "",
    "पुस्तकालय और लिपि नोट्स (Short Archive Note)": (
        "विषय: पांडुलिपि सूचीकरण और संरक्षण नोट्स (परीक्षण पाठ)\n\n"
        "प्राचीन दस्तावेज़ों का डिजिटल संरक्षण चार मुख्य चरणों में किया जाता है: "
        "पहला, उच्च रिज़ॉल्यूशन में स्पष्ट छायाचित्र लेना ताकि अक्षरों की रेखाएँ सुरक्षित रहें। "
        "दूसरा, ग्रेस्केल रूपांतरण, शोर हटाना और अनुकूली थ्रेशोल्डिंग (Adaptive Thresholding) से "
        "पृष्ठभूमि के धब्बों को कम करना। तीसरा, देवनागरी पाठ निकालने के लिए OCR का उपयोग करना "
        "और किसी मानव विशेषज्ञ द्वारा अशुद्धियों का सुधार करना। चौथा, सुधारे गए पाठ को छोटे अंशों में "
        "बाँटकर वेक्टर डेटाबेस में सुरक्षित करना ताकि शोधकर्ता प्रमाणिक संदर्भों के साथ प्रश्न पूछ सकें।"
    ),
}


def load_sample_manuscripts() -> Dict[str, str]:
    """Return available sample manuscript texts, loading the primary sample from disk."""
    catalog = dict(SAMPLE_MANUSCRIPTS)
    if DEFAULT_SAMPLE_FILE.exists():
        catalog["ज्ञान-संधि नमूना पांडुलिपि (Hindi Folio)"] = DEFAULT_SAMPLE_FILE.read_text(
            encoding="utf-8"
        ).strip()
    else:
        catalog["ज्ञान-संधि नमूना पांडुलिपि (Hindi Folio)"] = (
            "पांडुलिपियों के संरक्षण के लिए उन्हें नमी और कीटों से बचाकर सूखे कपड़े में रखना चाहिए। "
            "डिजिटल प्रतिलिपि से मूल अभिलेखों का सुरक्षित अध्ययन संभव होता है।"
        )
    return catalog


SAMPLE_QUESTIONS = [
    "इस पांडुलिपि के अनुसार सच्ची विद्या कैसे प्राप्त होती है?",
    "Which medicinal plants are mentioned and what caution is given?",
    "पांडुलिपियों को नमी और कीटों से बचाने के लिए क्या सलाह दी गई है?",
    "When is the best time for study and writing according to the text?",
    "What does the manuscript say about quantum computing? (Hallucination test)",
]

