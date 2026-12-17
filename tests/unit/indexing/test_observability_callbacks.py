# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Indexing must work whether or not wandb is installed and configured."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

from graphrag.callbacks.observability_callbacks import ObservabilityCallbacks
from graphrag.callbacks.workflow_callbacks_manager import WorkflowCallbacksManager
from graphrag.index.run.utils import create_callback_chain


def _registered(chain) -> list:
    assert isinstance(chain, WorkflowCallbacksManager)
    return chain._callbacks  # noqa: SLF001


def test_callback_chain_without_wandb(monkeypatch):
    # A None entry makes the import system raise ModuleNotFoundError.
    monkeypatch.setitem(sys.modules, "wandb", None)

    assert _registered(create_callback_chain(None)) == []


def test_callback_chain_when_wandb_init_fails(monkeypatch):
    init = MagicMock(side_effect=RuntimeError("api_key not configured"))
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(run=None, init=init))

    assert _registered(create_callback_chain(None)) == []
    init.assert_called_once()


def test_callback_chain_logs_to_wandb(monkeypatch):
    fake = SimpleNamespace(run=None, init=MagicMock(), log=MagicMock())
    monkeypatch.setitem(sys.modules, "wandb", fake)

    chain = create_callback_chain(None)
    assert isinstance(chain, WorkflowCallbacksManager)
    assert isinstance(_registered(chain)[0], ObservabilityCallbacks)

    chain.log_security_event("documents_blocked", 2)
    fake.log.assert_called_once_with({"security/documents_blocked": 2})
