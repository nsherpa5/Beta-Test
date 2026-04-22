# neuro/anatomy.py

"""
Channel-to-muscle mapping for Neuro20 Control Box.

Channel order is fixed by device firmware (confirmed by client).
Mapping must match vector ordering from loader → segments.

Active channels (1–9):
    ch1: Abdominals
    ch2: Left Biceps/Triceps
    ch3: Right Biceps/Triceps
    ch4: Right Back
    ch5: Left Back
    ch6: Glutes
    ch7: Left Quads/Hamstrings
    ch8: Right Quads/Hamstrings
    ch9: Pectorals/Deltoids

Reserved channels (10–15):
    Always 0.0 in all known product configurations.  If future firmware
    versions activate these channels, the loader and this mapping must be
    extended additively (PRD §5.6).

Laterality groups:
    Left:    ch2, ch5, ch7
    Right:   ch3, ch4, ch8
    Midline: ch1, ch6, ch9  (excluded from left-right asymmetry)
"""

MUSCLE_MAP = {
    "Abdominals": ["ch1"],
    "Left_Biceps_Triceps": ["ch2"],
    "Right_Biceps_Triceps": ["ch3"],
    "Right_Back": ["ch4"],
    "Left_Back": ["ch5"],
    "Glutes": ["ch6"],
    "Left_Quads_Hamstrings": ["ch7"],
    "Right_Quads_Hamstrings": ["ch8"],
    "Pectorals_Deltoids": ["ch9"],
}

LEFT_SIDE = [
    "Left_Biceps_Triceps",
    "Left_Back",
    "Left_Quads_Hamstrings",
]

RIGHT_SIDE = [
    "Right_Biceps_Triceps",
    "Right_Back",
    "Right_Quads_Hamstrings",
]