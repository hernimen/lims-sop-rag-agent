from langchain_core.tools import tool

# Fictional demo records; a real deployment would query the LIMS database.
_MOCK_SAMPLES: dict[str, dict] = {
    "SMP-1042": {"batch": "DEMO-A", "type": "Injectable", "pH": 7.1, "status": "In Analysis"},
    "SMP-2077": {"batch": "DEMO-B", "type": "Oral Solution", "pH": 5.5, "status": "Approved"},
}


@tool
def get_sample_data(sample_id: str) -> dict:
    """
    Fetch laboratory sample information such as batch, type, pH, and analysis status
    using a specific sample ID (e.g., 'SMP-1042').
    Use this tool whenever the user asks for details or data regarding a physical sample.
    """
    return _MOCK_SAMPLES.get(sample_id, {"error": "Sample ID not found"})
