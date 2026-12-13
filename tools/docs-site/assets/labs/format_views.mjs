import {controls, output, table, note, plot} from './controls.mjs';
import {formats, formatFacts, inspectFormattedNumber, representableSteps, describeNumber, exactDecimal} from './numbers.mjs';

export function mountNumbers(stage) {
  controls(stage, [
    {name:'format', label:'Number format', options:Object.entries(formats).map(([value, format])=>({value,label:format.name})), value:'bf16'},
    {name:'value', label:'Input number (binary64)', type:'text', value: stage.dataset.lab === 'num-plusone' ? '256' : '1.00390625'},
    {name:'flushing', label:'Illustrate subnormal flushing', type:'checkbox', value:false},
  ], configuration => {
    const host = output(stage); host.replaceChildren();
    const format = formats[configuration.format];
    const inspected = inspectFormattedNumber(configuration.value, format, Boolean(configuration.flushing));
    const {facts, displayed, binary, hex, plusOne} = inspected;
    if (stage.dataset.lab === 'num-count' || stage.dataset.lab === 'num-range') {
      table(host, ['Format','Storage bits','Encoding bits','Distinct finite values','Maximum finite','Smallest subnormal'],
        Object.values(formats).map(candidate => {const details = formatFacts(candidate);return [candidate.name,details.storageNote,details.bits,details.distinctFinite.toLocaleString('en-US'),describeNumber(details.maximum),details.minimumSubnormal === undefined?'integer context':describeNumber(details.minimumSubnormal)];}));
    }
    const bitLabel = facts.storageBits === facts.bits ? 'Storage bits' : 'Encoding bits';
    const unavailableBits = 'none (integers have no NaN encoding)';
    table(host, ['Property','Value'], [
      ['Selected format',format.name],['Memory storage bits',facts.storageNote],
      ['Stored result',displayed.bits === null ? 'unrepresentable' : describeNumber(displayed.value)],
      ['Rounding status',displayed.status],
      [bitLabel,binary ?? unavailableBits],['Hex',hex ?? unavailableBits],
      ['Exact stored decimal',displayed.bits === null ? 'unrepresentable' : exactDecimal(displayed.value)],
      ['Spacing at one',describeNumber(facts.stepAtOne)],
      ['Consecutive integers through',facts.integersThrough ?? 'integer range'],
      ['Adding one to the stored value, then storing',plusOne.bits === null ? 'unrepresentable' : describeNumber(plusOne.value)],
    ]);
    const steps = representableSteps(format,16,Number.isFinite(displayed.value)?Math.abs(displayed.value)||1:1);
    plot(host,[steps],['Adjacent nonnegative grid values around the selected binade']);
    if (stage.dataset.lab === 'num-gap' || stage.dataset.lab === 'num-steps') table(host,['Ordinal','Exact value'],steps.map((entry,index)=>[index,exactDecimal(entry)]));
    note(host,'BF16 rounds directly from the entered binary64 value; it does not first round through FP32. The TF32 grid uses a 19-bit encoding (1 sign, 8 exponent, 10 fraction; 11 bits of significand precision) inside a 32-bit FP32 memory container, and this lab rounds entered values to nearest, ties to even. FP8/INT formats and the TF32 grid are context, not engine route support.');
    note(host,'The flush toggle is a teaching assumption for floating-point subnormals, not an observation of FTZ/DAZ on this machine. Integer formats have no subnormals or NaN encoding, and INT illustrations are not the project’s nonlinear q8 moment codebooks.');
  });
}
