"""Compatibility API for Teacher's age lessons and CLI."""
from Assessment import assess_age, begin_echo_lesson
from Teacher import Teacher, main

save_checkpoint = Teacher.save_checkpoint
teach = Teacher.teach
begin_review = Teacher.begin_review
recall_diagnostics = Teacher.recall_diagnostics


class _Legacy(Teacher):
    """Preserve the injectable entry points of the old script."""
    @staticmethod
    def teach(*args, **kwargs):
        return teach(*args, **kwargs)

    @staticmethod
    def begin_echo_lesson(*args, **kwargs):
        return begin_echo_lesson(*args, **kwargs)

    @staticmethod
    def assess_age(*args, **kwargs):
        return assess_age(*args, **kwargs)


review_batch = _Legacy.review_batch
rehearse = _Legacy.rehearse
teach_math_course = _Legacy.teach_math_course


def run(config, output, target, epochs, *, prepare=None, guide_recall=None, review=False, **options):
    return _Legacy.educate_to_age(config, output, target, epochs, prepare=prepare,
                                   guide_recall=guide_recall, review=review, batch_size=1, **options)


if __name__ == '__main__':
    raise SystemExit(main())
