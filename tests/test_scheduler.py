import asyncio
import threading

import numpy as np
import pytest
from scheduler import BusyError, Sampling, Scheduler


def test_cancelled_waiter_does_not_consume_queue_capacity():
    async def run():
        # No worker step has run to prune the waiting queue.
        scheduler = Scheduler(None, max_pending=2)
        discarded = scheduler.submit([1], 1, Sampling())
        survivor = scheduler.submit([2], 1, Sampling())
        with pytest.raises(BusyError):
            scheduler.submit([3], 1, Sampling())

        discarded.cancelled = True
        replacement = scheduler.submit([3], 1, Sampling())
        assert list(scheduler.waiting) == [survivor, replacement]
        with pytest.raises(BusyError):
            scheduler.submit([4], 1, Sampling())

    asyncio.run(run())
