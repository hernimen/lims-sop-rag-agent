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
