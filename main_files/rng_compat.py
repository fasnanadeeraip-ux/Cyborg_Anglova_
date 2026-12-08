"""Compatibility fix for Gym 0.23.1 RNG deepcopy with NumPy 1.26+."""

from gym.utils.seeding import RandomNumberGenerator


def _compatible_generator_ctor(
    bit_generator_name="MT19937",
    bit_generator_ctor=None,
):
    if bit_generator_ctor is None:
        return _original_generator_ctor(bit_generator_name)

    return RandomNumberGenerator(bit_generator_ctor(bit_generator_name))


_original_generator_ctor = RandomNumberGenerator._generator_ctor

RandomNumberGenerator._generator_ctor = staticmethod(
    _compatible_generator_ctor
)
