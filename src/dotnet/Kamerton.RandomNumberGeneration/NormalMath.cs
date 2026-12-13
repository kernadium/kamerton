namespace Kamerton.RandomNumberGeneration;

internal interface INormalMath
{
    string Identity { get; }

    float Log32(float value);

    float Divide32(float numerator, float denominator);

    float SquareRoot32(float value);
}
