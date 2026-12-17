"""Render locale-independent application messages in the web layer."""

from __future__ import annotations

import logging
from collections.abc import Mapping

from babel.support import Translations

from arxiv_scrubber.domain.messages import Message

_LOG = logging.getLogger("arxiv_scrubber")

# English source text is deliberately kept here: domain and service modules only know codes.
MESSAGE_TEXTS: Mapping[str, str | tuple[str, str]] = {
    "profile.category_required": (
        "At least one arXiv category is needed because the digest only covers subscribed categories."
    ),
    "profile.category_invalid": "Each category must be a valid arXiv category code.",
    "profile.text_length": "Each %(kind)s must be between 1 and 500 characters.",
    "profile.method_length": "Method '%(method)s' must be between 1 and 200 characters.",
    "profile.method_duplicate": "Method '%(method)s' is duplicated.",
    "profile.method_category_invalid": "Method category '%(category)s' is not a valid arXiv category code.",
    "profile.method_category_duplicate": "Method category '%(category)s' is duplicated.",
    "profile.method_category_subscribed": "Method category '%(category)s' is already a subscribed category.",
    "profile.methods_disclosure": "Methods are sent to the language-model provider whenever papers are judged.",
    "profile.methods_disclosure_confirm": (
        "Methods are sent to the language-model provider whenever papers are judged. "
        "Please confirm that you understand."
    ),
    "claim.disclosure": "Claim texts are sent to the external language-model provider during deep analysis.",
    "claim.disclosure_confirm": (
        "Claim texts are sent to the external language-model provider during deep analysis. "
        "Please confirm that you understand."
    ),
    "claim.required": "Enter a research claim.",
    "claim.length": "A research claim must be at most 1000 characters.",
    "overview.period_order": "The start of the period must not be after its end.",
    "overview.period_future": "The period must not lie in the future.",
    "journal.period_order": 'The "From" date is after the "To" date. Change "From" to a day on or before "To".',
    "journal.period_future": 'The period lies in the future. Change "From" to today or an earlier day.',
    "journal.period_invalid": 'Enter "From" and "To" as dates, for example 2026-12-17.',
    "journal.export_busy": "An export is already running. Try again when it finishes.",
    "journal.export_empty": "Nothing to export for this filter.",
    "search.period_too_long": "At most 12 months — the limit protects your spending budget",
    "search.period_invalid": "The search end date cannot be earlier than the start date.",
    "estimate.input_invalid": "The estimate needs a valid paper, draft, count or period.",
    "review.period_invalid": "The review end date cannot be earlier than the start date.",
    "review.period_future": "The review end date cannot be in the future.",
    "review.period_too_long": "Initial reviews are limited to 12 months.",
    "review.limit_required": "A one-off review limit is required.",
    "review.limit_positive": "Enter the one-off review limit as an amount in USD, for example 0.50.",
    "review.limit_minimum": "The one-off review limit must be at least 0.01 USD.",
    "review.limit_precision": "The one-off review limit may have at most two decimal places.",
    "review.finished_only": "Only a finished review can be run again.",
    "review.awaiting_confirmation": "This review is not waiting for confirmation.",
    "review.provider_required": ("Connect a model on the Connections page before starting a review."),
    "review.models_required": "Choose the language models on the Connections page before starting a review.",
    "review.interest_required": "Add at least one topic or method to your interest profile before starting a review.",
    "review.active": "Another review is still in progress. Wait for it to finish.",
    "review.transition_invalid": "This review cannot move to that state.",
    "model.role_unavailable": ("The %(role)s model has no working connection. Configure it on the Connections page."),
    "model.connection_unavailable": "The model for evaluating papers is not connected.",
    "import.identifiers_required": "Enter at least one arXiv identifier.",
    "import.identifiers_invalid": "Not a valid arXiv identifier: %(identifiers)s",
    "draft.file_too_large": "The file is larger than 50 MB.",
    "draft.file_empty": "The file is empty.",
    "draft.file_not_pdf": "Only PDF documents are accepted.",
    "draft.proposals_required": "Select at least one proposed claim.",
    "draft.policy.generic": "Check this provider's data policy: it may keep what you send or use it to train models.",
    "draft.policy.openrouter_free": (
        "The free-model router picks a different model for each request, and free models may keep what is sent to them "
        "or use it for training."
    ),
    "draft.policy.gemini": "On the free tier Google may keep what you send and use it to improve its products.",
    "draft.policy.openai": "OpenAI may keep what you send for a limited time to check for abuse.",
    "draft.policy.anthropic": "Anthropic may keep what you send for a limited time to check for abuse.",
    "draft.policy.openrouter": "OpenRouter passes your draft to the model's provider, whose data policy applies.",
    "draft.policy.compatible": "The service behind this connection sets its own data policy; check it first.",
    "connection.preset_required": "Choose one of the listed options.",
    "connection.label_length": "Give the connection a name of 1 to %(max)s characters.",
    "connection.key_required": "Paste the key from the provider's page.",
    "connection.address_invalid": "Enter the provider's address, starting with http:// or https://.",
    "connection.missing": "This connection does not exist.",
    "connection.judging_model_missing": "This connection has no judging model.",
    "connection.role_invalid": "Choose reading or judging.",
    "connection.working_required": "Choose a connection that passed its test.",
    "connection.model_required": "Enter the model name, for example the one suggested for this connection.",
    "connection.in_use": "This connection is in use. Choose another connection for its roles first.",
    "category.custom_invalid": "Enter a valid arXiv category code, for example astro-ph.XY, and a short name.",
    "category.custom_exists": "Category '%(category)s' is already in the arXiv list.",
    "category.remove_not_custom": "Category '%(category)s' is not a custom category.",
    "category.remove_in_use": "Category '%(category)s' is used by your profile; remove it from the profile first.",
    "methods.added": ("Added %(count)s method to your profile.", "Added %(count)s methods to your profile."),
    "digest.paused.limit_reached": "The model limit was reached; unprocessed papers will continue at the next run.",
    "digest.paused.signed_out": "The model sign-in expired; unprocessed papers will continue after you sign in again.",
    "action.reason.limit_reached": "The model's limit was reached.",
    "action.reason.budget_reached": "The spending budget was reached.",
    "action.reason.signed_out": "The sign-in to the model provider expired.",
    "action.reason.model_unavailable": "No working model connection was available.",
    "action.reason.invalid_reply": "The model returned a reply in the wrong format.",
    "action.reason.provider_error": "The model provider kept failing.",
    "action.reason.refused": "The model provider refused the request.",
    "action.reason.interrupted": "A restart cut the work off.",
    "action.reason.job_error": "The work failed with an internal error.",
    "action.reason.unknown": "The reason was not recorded.",
    "action.next.resume_tomorrow": "Work continues tomorrow, when the budget or limit renews.",
    "action.next.none": "Nothing more will happen automatically.",
}


def _(message: str) -> str:
    """Mark an English source message for Babel without translating outside a request."""
    return message


# What a model role is called for the Researcher; the internal role names never reach a page.
ROLE_NAMES: Mapping[str, str] = {
    "reading": "paper reading",
    "judging": "paper judging",
    "judging_analysis": "analysis decision",
    "answering": "paper questions",
}


def ngettext(singular: str, plural: str, count: int) -> str:
    """Mark a plural English source message for Babel."""
    return singular if count == 1 else plural


# Babel extracts literal gettext calls rather than dictionary values.  These no-op calls keep the web-layer catalog
# complete while ``render_message`` performs the request-specific lookup above.
_EXTRACTED_MESSAGES = (
    _("At least one arXiv category is needed because the digest only covers subscribed categories."),
    _("Each category must be a valid arXiv category code."),
    _("Each %(kind)s must be between 1 and 500 characters."),
    _("Method '%(method)s' must be between 1 and 200 characters."),
    _("Method '%(method)s' is duplicated."),
    _("Method category '%(category)s' is not a valid arXiv category code."),
    _("Method category '%(category)s' is duplicated."),
    _("Method category '%(category)s' is already a subscribed category."),
    _("Methods are sent to the language-model provider whenever papers are judged."),
    _(
        "Methods are sent to the language-model provider whenever papers are judged. "
        "Please confirm that you understand."
    ),
    _("Claim texts are sent to the external language-model provider during deep analysis."),
    _(
        "Claim texts are sent to the external language-model provider during deep analysis. "
        "Please confirm that you understand."
    ),
    _("Enter a research claim."),
    _("A research claim must be at most 1000 characters."),
    _("The start of the period must not be after its end."),
    _("The period must not lie in the future."),
    _("An export is already running. Try again when it finishes."),
    _("Nothing to export for this filter."),
    _("At most 12 months — the limit protects your spending budget"),
    _("The search end date cannot be earlier than the start date."),
    _("The review end date cannot be earlier than the start date."),
    _("The review end date cannot be in the future."),
    _("Initial reviews are limited to 12 months."),
    _("A one-off review limit is required."),
    _("Enter the one-off review limit as an amount in USD, for example 0.50."),
    _("The one-off review limit may have at most two decimal places."),
    _("Enter a valid arXiv category code, for example astro-ph.XY, and a short name."),
    _("Category '%(category)s' is already in the arXiv list."),
    _("Category '%(category)s' is not a custom category."),
    _("Category '%(category)s' is used by your profile; remove it from the profile first."),
    _("Only a finished review can be run again."),
    _("This review is not waiting for confirmation."),
    _("Connect a model on the Connections page before starting a review."),
    _("Choose the language models on the Connections page before starting a review."),
    _("Add at least one topic or method to your interest profile before starting a review."),
    _("Another review is still in progress. Wait for it to finish."),
    _("This review cannot move to that state."),
    _("The %(role)s model has no working connection. Configure it on the Connections page."),
    _("The model for evaluating papers is not connected."),
    _("Connect it on the Connections page."),
    _("Enter at least one arXiv identifier."),
    _("Not a valid arXiv identifier: %(identifiers)s"),
    _("The file is larger than 50 MB."),
    _("The file is empty."),
    _("Only PDF documents are accepted."),
    _("Select at least one proposed claim."),
    _("Check this provider's data policy: it may keep what you send or use it to train models."),
    _(
        "The free-model router picks a different model for each request, and free models may keep what is sent to them "
        "or use it for training."
    ),
    _("On the free tier Google may keep what you send and use it to improve its products."),
    _("OpenAI may keep what you send for a limited time to check for abuse."),
    _("Anthropic may keep what you send for a limited time to check for abuse."),
    _("OpenRouter passes your draft to the model's provider, whose data policy applies."),
    _("The service behind this connection sets its own data policy; check it first."),
    _("Choose one of the listed options."),
    _("Give the connection a name of 1 to %(max)s characters."),
    _("Paste the key from the provider's page."),
    _("Enter the provider's address, starting with http:// or https://."),
    _("This connection does not exist."),
    _("This connection has no judging model."),
    _("Choose reading or judging."),
    _("Choose a connection that passed its test."),
    _("Enter the model name, for example the one suggested for this connection."),
    _("This connection is in use. Choose another connection for its roles first."),
    _("The one-off review limit must be at least 0.01 USD."),
    ngettext("Added %(count)s method to your profile.", "Added %(count)s methods to your profile.", 2),
    _("The model limit was reached; unprocessed papers will continue at the next run."),
    _("The model sign-in expired; unprocessed papers will continue after you sign in again."),
    _("The model's limit was reached."),
    _("The spending budget was reached."),
    _("The sign-in to the model provider expired."),
    _("No working model connection was available."),
    _("The model returned a reply in the wrong format."),
    _("The model provider kept failing."),
    _("The model provider refused the request."),
    _("A restart cut the work off."),
    _("The work failed with an internal error."),
    _("The reason was not recorded."),
    _("Work continues tomorrow, when the budget or limit renews."),
    _("Nothing more will happen automatically."),
    _("paper reading"),
    _("paper judging"),
    _("analysis decision"),
    _("paper questions"),
)


def role_name(role: str, translations: Translations | None = None) -> str:
    """The Researcher-facing name of a model role."""
    source = ROLE_NAMES.get(role, role)
    return translations.gettext(source) if translations else source


def role_title(role: str, translations: Translations | None = None) -> str:
    """The Researcher-facing name of a model role, capitalised for a heading."""
    name = role_name(role, translations)
    return name[:1].upper() + name[1:]


def render_message(message: Message, translations: Translations | None = None) -> str:
    """Translate one code, falling back safely when an implementation missed a mapping."""
    source = MESSAGE_TEXTS.get(message.code)
    if source is None:
        _LOG.error("unknown user-visible message code: %s", message.code)
        return translations.gettext("Something went wrong.") if translations else "Something went wrong."
    if isinstance(source, tuple):
        count = message.params.get("count", 0)
        text = translations.ngettext(*source, int(count)) if translations else (source[0] if count == 1 else source[1])
    else:
        text = translations.gettext(source) if translations else source
    params = message.params
    if message.code == "model.role_unavailable":
        params = {**params, "role": role_name(str(params["role"]), translations)}
    return text % params
