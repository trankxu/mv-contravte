"""Multi-view VTE Detection from Cardiac Cine MRI.

Architecture:
- Separate CNN encoders for each view (2ch, 3ch, 4ch)
- Shared ViT encoder
- View-aware attention fusion
- Handles variable views per patient
"""

__version__ = "0.2.0"