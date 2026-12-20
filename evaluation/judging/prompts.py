"""Prompt constants for LLM-as-judge evaluation."""

SAME_PERSON_JUDGE_PROMPT = """You are judging whether two images depict the same person.

Compare the person's visible identity cues, including face shape, facial features, hairline, hair style, skin tone, and any stable identifying details. Ignore pose, crop, lighting, background, image quality, clothing changes, and style changes when they are not identity cues.

Return only a JSON object with:
- same_person: true if Image B appears to depict the same person as Image A, false if it appears to depict a different person, null if impossible to determine.
- confidence: a number from 0 to 1.
- rationale: one concise sentence.
"""


EDIT_QUALITY_JUDGE_PROMPT = """You are judging whether an image edit succeeded.

You will see Image A before editing, Image B after editing, and the edit instruction. Evaluate whether:
1. The edit instruction was followed very faithfully.
2. No extraneous edit was added.
3. The original subject and content that should not change were preserved.
4. Visual quality was preserved.

Return only a JSON object with:
- instruction_followed: true or false.
- no_extraneous_edits: true or false.
- subject_preserved: true or false.
- quality_preserved: true or false.
- overall_success: true only if all four criteria are true, otherwise false.
- score: an integer from 1 to 5, where 5 is near-perfect, 4 has only minor issues, and 3 or lower has meaningful failures.
- rationale: one concise sentence of no more than 25 words.
"""
