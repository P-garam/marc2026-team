"""Internal-result to GroundingResult conversion (planned).

Intended responsibility: this is the only module that should construct
`marc_sdk.types.GroundingResult` (the official submission type). It will
take the team's internal selection + world-coordinate results and map them
onto `GroundingResult`'s fields, without introducing a duplicate/competing
result type.

TODO: no conversion logic implemented yet.
"""
