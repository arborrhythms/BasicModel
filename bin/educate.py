"""Compatibility imports and CLI for Teacher's developmental course."""
from Assessment import assess_age, _text_row
from Teacher import Teacher, main
from TeachingMaterials import (ROOT, LEVELS, Question, checked_rows, questions, math_questions,
                               graded_cohorts, cloud_questions, modal_questions, passage_questions,
                               ComparisonQuestion, personality_questions, concept_evidence,
                               personality_observations, speech_questions,
                               completed_stages, assembly_manifest_sha256)
import TeachingMaterials

final_transfer = Teacher.final_transfer
train_cut = Teacher.train_cut
teach = Teacher.teach
save_checkpoint = Teacher.save_checkpoint
train_early = Teacher.educate_to_age


def load_speech(local_root):
    return TeachingMaterials.load_speech(local_root, digest=assembly_manifest_sha256)


def cohorts(local_root, speech=None):
    return TeachingMaterials.cohorts(local_root, load_speech(local_root) if speech is None else speech)


def _course():
    # Existing notebook callers can replace individual lesson functions.
    class Course(Teacher):
        pass
    for name, fn in dict(teach=teach, score=_text_row, assess_age=assess_age, cohorts=cohorts,
                         educate_to_age=train_early, load_speech=load_speech, final_transfer=final_transfer).items():
        setattr(Course, name, staticmethod(fn))
    return Course


def practice_recall(*args, **kwargs):
    return _course().practice_recall(*args, **kwargs)


def run(*args, **kwargs):
    return _course().run_curriculum(*args, **kwargs)


if __name__ == '__main__':
    raise SystemExit(main())
