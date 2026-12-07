"""Proof-carrying chess (PCC): proof search, DAG certificates with shared
subproofs and symmetry reduction, a compact binary certificate format and an
independent verifier.

Trust boundary: only ``qchess.pcc.verifier`` (plus python-chess) is trusted.
Everything else -- searches, tablebases, the builder, the encoder -- may be
wrong without making a false claim verifiable.
"""
