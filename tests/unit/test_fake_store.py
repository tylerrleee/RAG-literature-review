from __future__ import annotations

import pytest

from tests.contract import StoreContract
from tests.fakes import FakeStore


class TestFakeStoreContract(StoreContract):
    @pytest.fixture
    def store(self) -> FakeStore:
        return FakeStore()

    @pytest.fixture
    def collection(self) -> str:
        return "t-fake"
