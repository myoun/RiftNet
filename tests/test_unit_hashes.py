import pickle
import unittest
from itertools import count

from riftnet.unit_hashes import install_unit_hashes, unit_hash_scope


class ExampleUnit:
    pass


class UnitHashTests(unittest.TestCase):
    def test_pin_is_per_creation_scope_and_survives_pickle(self):
        old = ExampleUnit()
        old_hash = hash(old)
        install_unit_hashes(ExampleUnit)
        install_unit_hashes(ExampleUnit)
        with unit_hash_scope(count()):
            first = ExampleUnit()
            members = {first}
            with unit_hash_scope(count()):
                other_session = ExampleUnit()
                self.assertEqual(hash(other_session), 0)
            second = ExampleUnit()

        self.assertIn(first, members)
        self.assertNotIn(other_session, members)
        self.assertEqual(hash(pickle.loads(pickle.dumps(second))), 1)
        self.assertEqual(hash(old), old_hash)
        unpinned = ExampleUnit()
        self.assertEqual(hash(unpinned), object.__hash__(unpinned))
