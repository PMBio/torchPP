"""Metrics of other papers, implemented for reproduction and not part of the headline evaluation.

Each module follows the protocol of one benchmark and takes raw times and types: it does not apply
token roles. ``horizon`` (HoTPP), ``unmarked`` (AddThin, EventFlow, EditPP; needs scipy) and
``fixed_count`` (UFM-TPP). They are imported on demand.
"""
