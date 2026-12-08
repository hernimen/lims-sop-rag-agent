"""Labelled benchmark cases grounded in the documents shipped in ``data/``.

Every answerable case cites the file it comes from, and every required fact
appears in that file. Unanswerable cases check that the agent abstains instead
of inventing an answer.
"""

from __future__ import annotations

from eval.benchmark import BenchmarkCase

AUTOCLAVE = "sop_autoclave_operation_2023.pdf"
LAB_MANUAL = "SOP_Labs.pdf"
GENERAL_LAB = "sop_general_lab_2016-01.pdf"
SPILLS = "sop_hazmat_spill_response.pdf"
BMBL = "biosafety_microbiological_biomedical_laboratories_6th_edition.pdf"


def build_default_benchmark_cases() -> list[BenchmarkCase]:
    return [
        BenchmarkCase(
            id="autoclave-liquid-fill",
            question="How full can containers of liquid be when loading the autoclave?",
            expected_sources=(AUTOCLAVE,),
            required_facts=("75%|75 %|75 percent",),
        ),
        BenchmarkCase(
            id="autoclave-liquid-cycle",
            question="Which autoclave cycle should be used for liquids?",
            expected_sources=(AUTOCLAVE,),
            required_facts=("slow exhaust",),
        ),
        BenchmarkCase(
            id="autoclave-ppe",
            question="What personal protective equipment is required to use the autoclave?",
            expected_sources=(AUTOCLAVE,),
            required_facts=("heat", "goggles|face shield|eye protection", "lab coat"),
        ),
        BenchmarkCase(
            id="autoclave-inspection",
            question="How often must autoclaves be inspected?",
            expected_sources=(AUTOCLAVE,),
            required_facts=("annual|once a year|every year|yearly",),
        ),
        BenchmarkCase(
            id="autoclave-accident-report",
            question="After an autoclave injury, how soon must the accident report be filed?",
            expected_sources=(AUTOCLAVE,),
            required_facts=("24 hour",),
        ),
        BenchmarkCase(
            id="laminar-uv",
            question="How long should the UV light of the laminar air flow be switched on?",
            expected_sources=(LAB_MANUAL,),
            required_facts=("45-60|45 to 60|45 and 60",),
        ),
        BenchmarkCase(
            id="oven-clearance",
            question="How much clearance does the laboratory oven need around it?",
            expected_sources=(LAB_MANUAL,),
            required_facts=('6 inch|six inch|6"',),
        ),
        BenchmarkCase(
            id="haemocytometer-settle",
            question="How long should cells settle on the haemocytometer before counting?",
            expected_sources=(LAB_MANUAL,),
            required_facts=("5-10|5 to 10|5 and 10",),
        ),
        BenchmarkCase(
            id="eyewash-duration",
            question="How long should eyes be flushed at the eyewash station after a splash?",
            expected_sources=(GENERAL_LAB,),
            required_facts=("15 min|fifteen min",),
        ),
        BenchmarkCase(
            id="chemical-waste-disposal",
            question="Within how many days must routinely generated chemical waste be disposed of?",
            expected_sources=(GENERAL_LAB,),
            required_facts=("90",),
        ),
        BenchmarkCase(
            id="spill-report-deadline",
            question="How soon must the spill report form be submitted after a minor spill?",
            expected_sources=(SPILLS,),
            required_facts=("3 day|three day",),
        ),
        BenchmarkCase(
            id="spill-unknown-material",
            question="What should employees do in a large spill of an unknown material?",
            expected_sources=(SPILLS,),
            required_facts=("evacuate", "fire alarm"),
        ),
        BenchmarkCase(
            id="spill-absorbent-technique",
            question="How should loose spill control material be applied to a minor spill?",
            expected_sources=(SPILLS,),
            required_facts=("outside|outer|perimeter", "centre|center|inward|middle"),
        ),
        BenchmarkCase(
            id="bmbl-tuberculosis-cultures",
            question=(
                "Which biosafety level is recommended for propagating cultures of "
                "Mycobacterium tuberculosis?"
            ),
            expected_sources=(BMBL,),
            required_facts=("bsl-3|biosafety level 3|bsl3",),
        ),
        BenchmarkCase(
            id="abstain-unknown-reagent",
            question="What is the shelf life of reagent XR-77 after opening?",
            should_abstain=True,
        ),
        BenchmarkCase(
            id="abstain-missing-equipment-limit",
            question="What is the maximum rotor speed for the C-900 centrifuge?",
            should_abstain=True,
        ),
        BenchmarkCase(
            id="abstain-out-of-scope",
            question="What's the weather like in London today?",
            should_abstain=True,
        ),
    ]


def build_holdout_benchmark_cases() -> list[BenchmarkCase]:
    """Questions kept out of tuning, to check that improvements carry over.

    Written after the retrieval and prompt changes were made against the
    default set; every fact was checked against the cleaned PDF text.
    """
    return [
        BenchmarkCase(
            id="holdout-autoclave-glassware-cycle",
            question="Which autoclave cycle should be used for glassware?",
            expected_sources=(AUTOCLAVE,),
            required_facts=("fast exhaust",),
        ),
        BenchmarkCase(
            id="holdout-autoclave-forbidden-materials",
            question="Which materials must not be autoclaved?",
            expected_sources=(AUTOCLAVE,),
            required_facts=("chemical|bleach|disinfectant", "radioactive"),
        ),
        BenchmarkCase(
            id="holdout-autoclave-tape",
            question="How does autoclave tape show that it was exposed to high temperatures?",
            expected_sources=(AUTOCLAVE,),
            required_facts=("black line|black stripe|black mark",),
        ),
        BenchmarkCase(
            id="holdout-lab-manual-sterilization-time",
            question="According to the lab manual, how long should the autoclave run to sterilize?",
            expected_sources=(LAB_MANUAL,),
            required_facts=("15-20|15 to 20|15 and 20",),
        ),
        BenchmarkCase(
            id="holdout-hot-plate-stabilize",
            question=(
                "How long should you wait for the hot plate and liquid temperatures to stabilize?"
            ),
            expected_sources=(LAB_MANUAL,),
            required_facts=("10 min|ten min",),
        ),
        BenchmarkCase(
            id="holdout-emergency-shower",
            question=(
                "After a chemical spill on your clothes, "
                "how long should you use the emergency shower?"
            ),
            expected_sources=(GENERAL_LAB,),
            required_facts=("15 min|fifteen min",),
        ),
        BenchmarkCase(
            id="holdout-spill-disposal-extension",
            question=(
                "Which phone extension gives disposal instructions after a spill is cleaned up?"
            ),
            expected_sources=(SPILLS,),
            required_facts=("32999",),
        ),
        BenchmarkCase(
            id="holdout-bmbl-bsl1-agents",
            question="What kind of agents is Biosafety Level 1 suitable for?",
            expected_sources=(BMBL,),
            required_facts=(
                "not known to consistently cause disease|well-characterized|well characterized",
            ),
        ),
        BenchmarkCase(
            id="holdout-abstain-ph-meter-calibration",
            question="How often must the PH-450 pH meter be calibrated?",
            should_abstain=True,
        ),
        BenchmarkCase(
            id="holdout-abstain-vacation-policy",
            question="How many vacation days do lab staff get per year?",
            should_abstain=True,
        ),
    ]
