"""Regression tests for reviewed fact-extraction failure patterns."""

from __future__ import annotations

import unittest

try:
    from .fact_extraction import extract_facts
except ImportError:  # Direct script execution from the repository root.
    from fact_extraction import extract_facts


def compact(text: str) -> set[tuple[object, ...]]:
    return {
        (fact["type"], fact["value"], fact["status"], fact["body_site"], fact["affected_side"])
        for fact in extract_facts(text)
    }


class FactExtractionRegressionTests(unittest.TestCase):
    def test_negation_variants(self) -> None:
        facts = compact("It isn't swollen. No chest pain; knee pain none.")
        self.assertIn(("symptom", "swelling", "absent", None, None), facts)
        self.assertIn(("symptom", "pain", "absent", "chest", None), facts)
        self.assertIn(("symptom", "pain", "absent", None, None), compact("I am free of pain."))

    def test_negation_does_not_leak_into_later_positive_clause(self) -> None:
        facts = compact("I have no back pain, but now I have pain in my right knee.")
        self.assertIn(("symptom", "pain", "absent", "back", None), facts)
        self.assertIn(("symptom", "pain", "present", "knee", "right"), facts)

    def test_uncertainty_is_local_to_its_clause(self) -> None:
        facts = compact("Maybe I have chest pain. My right foot hurts.")
        self.assertIn(("symptom", "pain", "uncertain", "chest", None), facts)
        self.assertIn(("symptom", "pain", "present", "foot", "right"), facts)

    def test_low_severity_is_not_negation(self) -> None:
        facts = compact("It was not severe because it only hurt when I took a breath. It is not very painful now.")
        self.assertIn(("symptom", "pain", "present", None, None), facts)
        self.assertNotIn(("symptom", "pain", "absent", None, None), facts)

    def test_common_inflected_forms(self) -> None:
        facts = compact("My hands are aching and my fingers tingle; the ankle is painful.")
        self.assertIn(("symptom", "pain", "present", "hand", None), facts)
        self.assertIn(("symptom", "tingling", "present", "finger", None), facts)
        self.assertIn(("symptom", "pain", "present", "ankle", None), facts)

    def test_coordinated_body_sites_attach_to_symptom(self) -> None:
        facts = compact("I have pain in my neck and both shoulders.")
        self.assertIn(("symptom", "pain", "present", "neck", None), facts)
        self.assertIn(("symptom", "pain", "present", "shoulder", "left"), facts)
        self.assertIn(("symptom", "pain", "present", "shoulder", "right"), facts)

    def test_laterality_uses_site_relation_not_incidental_right(self) -> None:
        facts = compact("The pain is right in the middle of my chest.")
        self.assertIn(("symptom", "pain", "present", "chest", None), facts)

    def test_movement_destination_is_not_symptom_site(self) -> None:
        facts = compact("My knee hurts when I bend my leg toward my chest.")
        self.assertIn(("symptom", "pain", "present", "knee", None), facts)
        self.assertNotIn(("symptom", "pain", "present", "chest", None), facts)

    def test_a_later_site_for_another_finding_is_not_reused(self) -> None:
        facts = compact("I feel tingling in my arm and foot, also having tightness in my chest.")
        self.assertIn(("symptom", "tingling", "present", "arm", None), facts)
        self.assertIn(("symptom", "tingling", "present", "foot", None), facts)
        self.assertNotIn(("symptom", "tingling", "present", "chest", None), facts)

    def test_earlier_unrelated_symptom_does_not_inherit_later_site(self) -> None:
        facts = compact("I feel dizzy and weak and have tingling in my right arm.")
        self.assertIn(("symptom", "dizziness", "present", None, None), facts)
        self.assertIn(("symptom", "tingling", "present", "arm", "right"), facts)

    def test_metaphorical_pain_is_filtered(self) -> None:
        self.assertEqual(compact("I do not want to be a pain to my roommate."), set())

    def test_side_carries_along_explicit_anatomy_chain(self) -> None:
        facts = compact("The pain starts in my upper left arm and goes all the way down to my fingers.")
        self.assertIn(("symptom", "pain", "present", "finger", "left"), facts)

    def test_explicitly_excluded_site_is_not_attached(self) -> None:
        facts = compact("The pain when swallowing is not in my throat.")
        self.assertNotIn(("symptom", "pain", "present", "throat", None), facts)

    def test_ride_and_drive_limitations(self) -> None:
        facts = compact("I can't sit or ride for long, and have trouble driving.")
        self.assertIn(("function_limitation", "sitting", "present", None, None), facts)
        self.assertIn(("function_limitation", "riding", "present", None, None), facts)
        self.assertIn(("function_limitation", "driving", "present", None, None), facts)

    def test_nearest_limitation_cue_is_used(self) -> None:
        facts = compact("It is hard to get dressed, and later I find it hard to walk.")
        self.assertIn(("function_limitation", "walking", "present", None, None), facts)

    def test_pronoun_linked_symptom_uses_recent_site(self) -> None:
        facts = compact("I have lumps in both legs and they are very painful.")
        self.assertIn(("symptom", "pain", "present", "leg", "left"), facts)
        self.assertIn(("symptom", "pain", "present", "leg", "right"), facts)

    def test_relative_clause_does_not_break_site_list(self) -> None:
        facts = compact("I have pain in my right wrist, which is my dominant hand, ankles, and toes.")
        self.assertIn(("symptom", "pain", "present", "wrist", "right"), facts)
        self.assertIn(("symptom", "pain", "present", "ankle", None), facts)
        self.assertIn(("symptom", "pain", "present", "toe", None), facts)

    def test_breathlessness_and_other_symptoms(self) -> None:
        facts = compact("I struggle to breath, feel dizzy, and sometimes throw up and cough.")
        self.assertIn(("symptom", "breathlessness", "present", None, None), facts)
        self.assertIn(("symptom", "dizziness", "present", None, None), facts)
        self.assertIn(("symptom", "vomiting", "present", None, None), facts)
        self.assertIn(("symptom", "cough", "present", None, None), facts)

    def test_whole_body_is_a_specific_site(self) -> None:
        facts = compact("My whole body is in pain.")
        self.assertIn(("symptom", "pain", "present", "whole body", None), facts)

    def test_inability_without_pain_is_not_marked_absent(self) -> None:
        facts = compact("Unable to lift my right arm upward without pain.")
        self.assertNotIn(("symptom", "pain", "absent", None, None), facts)
        self.assertIn(("function_limitation", "lifting", "present", "arm", "right"), facts)

    def test_coordinated_sites_after_joint_are_attached(self) -> None:
        facts = compact("I have pain mainly in the joint of my right wrist, ankles, and toes.")
        self.assertIn(("symptom", "pain", "present", "wrist", "right"), facts)
        self.assertIn(("symptom", "pain", "present", "ankle", None), facts)
        self.assertIn(("symptom", "pain", "present", "toe", None), facts)

    def test_activity_laterality_can_be_stated_in_message_heading(self) -> None:
        facts = compact("Right arm, around middle, hurts.\nUnable to lift arm upward without pain.")
        self.assertIn(("function_limitation", "lifting", "present", "arm", "right"), facts)


if __name__ == "__main__":
    unittest.main()
