/** Exact unsigned Philox/full24 teaching primitive, checked against the canonical owner. */
const wordMask = (1n << 32n) - 1n;
const addressMaximum = (1n << 64n) - 1n;

function multiplyWords(left, right) {
  const product = BigInt(left) * BigInt(right);
  return [Number((product >> 32n) & wordMask), Number(product & wordMask)];
}

export function philoxWords(counter, key) {
  if (counter.length !== 4 || key.length !== 2 || ![...counter, ...key].every(word => Number.isSafeInteger(word) && word >= 0 && word <= 0xffffffff)) throw new Error('Philox requires four counter and two key uint32 words');
  let [counterZero, counterOne, counterTwo, counterThree] = counter;
  let [keyZero, keyOne] = key;
  for (let round = 0; round < 10; round += 1) {
    const [highZero, lowZero] = multiplyWords(0xd2511f53, counterZero);
    const [highOne, lowOne] = multiplyWords(0xcd9e8d57, counterTwo);
    [counterZero, counterOne, counterTwo, counterThree] = [
      (highOne ^ counterOne ^ keyZero) >>> 0, lowOne,
      (highZero ^ counterThree ^ keyOne) >>> 0, lowZero];
    if (round < 9) {
      keyZero = (keyZero + 0x9e3779b9) >>> 0;
      keyOne = (keyOne + 0xbb67ae85) >>> 0;
    }
  }
  return [counterZero, counterOne, counterTwo, counterThree];
}

export function wordsAtAddress(seedText, counterText, streamText = '0') {
  const parse = text => {
    if (!/^(?:0x[0-9a-f]+|[0-9]+)$/i.test(text)) throw new Error('Use a nonnegative decimal or hexadecimal whole number');
    const value = BigInt(text);
    if (value > addressMaximum) throw new Error('Address exceeds uint64');
    return value;
  };
  const seed = parse(seedText), counter = parse(counterText), stream = parse(streamText);
  return philoxWords([Number(counter & wordMask), Number(counter >> 32n), Number(stream & wordMask), Number(stream >> 32n)],
    [Number(seed & wordMask), Number(seed >> 32n)]);
}

export const uniformFraction = word => (word >>> 8) * 2 ** -24;
