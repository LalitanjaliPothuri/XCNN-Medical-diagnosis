"""
Disease Information Database
Simple theoretical explanations shown alongside predictions.
For educational purposes only — not medical advice.
"""

DISEASE_INFO = {

    # ── Chest ──────────────────────────────────────────────────────────
    "Normal": {
        "summary": "No visible signs of disease in the lung fields.",
        "details": "The lungs appear clear with normal lung markings, no "
                    "fluid buildup, no opacity, and a normal heart size. "
                    "This is the expected appearance of a healthy chest X-ray.",
    },
    "Pneumonia": {
        "summary": "Infection causing inflammation in the air sacs of the lungs.",
        "details": "Pneumonia occurs when the alveoli (tiny air sacs) fill with "
                    "fluid or pus, usually due to bacterial, viral, or fungal "
                    "infection. On X-rays it appears as white, cloudy patches "
                    "(opacities) in the lung fields. Common symptoms include "
                    "cough, fever, chest pain, and difficulty breathing.",
    },
    "COVID-19": {
        "summary": "Viral respiratory infection caused by SARS-CoV-2.",
        "details": "COVID-19 often shows ground-glass opacities (hazy patches) "
                    "in both lungs, typically in the lower and peripheral "
                    "regions. It causes inflammation of the lung tissue and "
                    "can range from mild to severe respiratory distress.",
    },
    "Tuberculosis": {
        "summary": "Chronic bacterial infection caused by Mycobacterium tuberculosis.",
        "details": "TB primarily affects the lungs, causing cavities, "
                    "consolidation, and scarring, often in the upper lobes. "
                    "It spreads through airborne droplets and requires "
                    "prolonged antibiotic treatment.",
    },
    "Pleural Effusion": {
        "summary": "Abnormal buildup of fluid between the lung and chest wall.",
        "details": "This occurs when excess fluid accumulates in the pleural "
                    "space, often due to infection, heart failure, or cancer. "
                    "On X-ray it appears as a blunting of the costophrenic "
                    "angle or a dense white region at the lung base.",
    },

    # ── Brain ──────────────────────────────────────────────────────────
    "notumor": {
        "summary": "No abnormal mass detected in brain tissue.",
        "details": "The brain scan shows normal anatomical structures with "
                    "no evidence of tumor growth, mass effect, or abnormal "
                    "tissue density.",
    },
    "glioma": {
        "summary": "Tumor arising from glial cells that support neurons.",
        "details": "Gliomas originate in the brain's glial tissue and can "
                    "range from slow-growing to highly aggressive. They often "
                    "appear as irregular masses with surrounding swelling "
                    "(edema) on MRI scans.",
    },
    "meningioma": {
        "summary": "Tumor arising from the meninges (brain's protective layers).",
        "details": "Meningiomas grow from the membranes surrounding the brain "
                    "and spinal cord. Most are benign and slow-growing, "
                    "appearing as well-defined round masses attached to the "
                    "skull's inner lining.",
    },
    "pituitary": {
        "summary": "Tumor in the pituitary gland at the base of the brain.",
        "details": "Pituitary tumors affect the gland responsible for "
                    "hormone regulation. They can cause hormonal imbalances "
                    "and, depending on size, may press on nearby optic nerves "
                    "affecting vision.",
    },

    # ── Skin ───────────────────────────────────────────────────────────
    "Melanoma": {
        "summary": "Most dangerous form of skin cancer, arising from pigment cells.",
        "details": "Melanoma develops in melanocytes (pigment-producing cells) "
                    "and can spread rapidly to other organs if untreated. "
                    "Warning signs follow the ABCDE rule: Asymmetry, Border "
                    "irregularity, Color variation, Diameter >6mm, Evolving "
                    "appearance.",
    },
    "Melanocytic_Nevi": {
        "summary": "Common mole — a benign cluster of pigment cells.",
        "details": "Nevi (moles) are typically harmless growths of melanocytes. "
                    "They are usually symmetrical, evenly colored, and stable "
                    "in size over time, distinguishing them from melanoma.",
    },
    "Basal_Cell_Carcinoma": {
        "summary": "Most common type of skin cancer, rarely spreads.",
        "details": "Basal cell carcinoma arises from basal cells in the skin's "
                    "outer layer. It grows slowly and rarely metastasizes, but "
                    "can cause local tissue damage if untreated. Often appears "
                    "as a pearly bump or flat scaly patch.",
    },
    "Actinic_Keratosis": {
        "summary": "Precancerous rough, scaly patch caused by sun damage.",
        "details": "Actinic keratosis results from years of UV exposure and "
                    "can potentially progress to squamous cell carcinoma if "
                    "left untreated. Appears as dry, rough, scaly patches on "
                    "sun-exposed skin.",
    },
    "Benign_Keratosis": {
        "summary": "Non-cancerous skin growth, often age-related.",
        "details": "These are harmless skin lesions including seborrheic "
                    "keratoses, which appear as waxy, raised, brown or black "
                    "growths. They are extremely common with age and require "
                    "no treatment unless cosmetically bothersome.",
    },
    "Dermatofibroma": {
        "summary": "Benign fibrous nodule in the skin's deeper layer.",
        "details": "Dermatofibromas are firm, small benign growths often "
                    "triggered by minor skin trauma like insect bites. They "
                    "are harmless and typically appear as a small, firm, "
                    "reddish-brown bump.",
    },
    "Vascular_Lesion": {
        "summary": "Abnormal cluster of blood vessels in the skin.",
        "details": "Vascular lesions include birthmarks, angiomas, and other "
                    "blood vessel abnormalities. Most are benign and present "
                    "from birth or develop due to sun damage or aging.",
    },

    # ── General fallback ───────────────────────────────────────────────
    "Normal - General": {
        "summary": "No abnormality detected.",
        "details": "The scan shows no significant deviation from expected "
                    "normal anatomical appearance.",
    },
    "Abnormal - Class A": {
        "summary": "Abnormal finding detected — Class A pattern.",
        "details": "The model identified a pattern consistent with Class A "
                    "abnormalities. Please consult a specialist for detailed "
                    "interpretation.",
    },
    "Abnormal - Class B": {
        "summary": "Abnormal finding detected — Class B pattern.",
        "details": "The model identified a pattern consistent with Class B "
                    "abnormalities. Please consult a specialist for detailed "
                    "interpretation.",
    },
    "Abnormal - Class C": {
        "summary": "Abnormal finding detected — Class C pattern.",
        "details": "The model identified a pattern consistent with Class C "
                    "abnormalities. Please consult a specialist for detailed "
                    "interpretation.",
    },
}


def get_disease_info(disease_name: str) -> dict:
    """
    Look up explanation for a predicted disease class.

    Args:
        disease_name: predicted class label (must match DISEASE_CLASSES)

    Returns:
        dict with 'summary' and 'details' keys.
        Returns a safe fallback if name is not found.
    """
    return DISEASE_INFO.get(disease_name, {
        "summary": "No additional information available for this class.",
        "details": "This prediction did not match any entry in the "
                    "disease information database.",
    })
