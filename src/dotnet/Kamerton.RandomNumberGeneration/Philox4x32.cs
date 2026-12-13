using System;

namespace Kamerton.RandomNumberGeneration;

internal readonly record struct PhiloxCounter(uint CounterZero, uint CounterOne, uint CounterTwo, uint CounterThree);

internal readonly record struct PhiloxKey(uint KeyZero, uint KeyOne);

internal readonly record struct PhiloxWords(uint WordZero, uint WordOne, uint WordTwo, uint WordThree)
{
    internal uint WordAt(int lane)
    {
        return lane switch
        {
            0 => WordZero,
            1 => WordOne,
            2 => WordTwo,
            3 => WordThree,
            _ => throw new ArgumentOutOfRangeException(nameof(lane)),
        };
    }
}

internal static class Philox4x32
{
    // Contract: PRNG-001 fixes these Random123 Philox4x32-10 values. Changing any
    // value changes every generated word and is therefore a major contract event.
    private const uint MultiplierZero = 0xD251_1F53U;
    private const uint MultiplierOne = 0xCD9E_8D57U;
    private const uint KeyIncrementZero = 0x9E37_79B9U;
    private const uint KeyIncrementOne = 0xBB67_AE85U;
    private const int RoundCount = 10;

    // Derived: each counter/key word is an unsigned 32-bit value.
    private const int WordBitCount = 32;

    internal static PhiloxWords Generate(PhiloxCounter counter, PhiloxKey key)
    {
        uint counterZero = counter.CounterZero;
        uint counterOne = counter.CounterOne;
        uint counterTwo = counter.CounterTwo;
        uint counterThree = counter.CounterThree;
        uint keyZero = key.KeyZero;
        uint keyOne = key.KeyOne;

        for (int roundNumber = 0; roundNumber < RoundCount; roundNumber++)
        {
            (uint productZeroHigh, uint productZeroLow) = MultiplyHighLow(MultiplierZero, counterZero);
            (uint productOneHigh, uint productOneLow) = MultiplyHighLow(MultiplierOne, counterTwo);
            counterZero = productOneHigh ^ counterOne ^ keyZero;
            counterOne = productOneLow;
            counterTwo = productZeroHigh ^ counterThree ^ keyOne;
            counterThree = productZeroLow;
            if (roundNumber + 1 < RoundCount)
            {
                keyZero = unchecked(keyZero + KeyIncrementZero);
                keyOne = unchecked(keyOne + KeyIncrementOne);
            }
        }

        return new PhiloxWords(counterZero, counterOne, counterTwo, counterThree);
    }

    private static (uint High, uint Low) MultiplyHighLow(uint left, uint right)
    {
        ulong product = (ulong)left * right;
        return (unchecked((uint)(product >> WordBitCount)), unchecked((uint)product));
    }
}
