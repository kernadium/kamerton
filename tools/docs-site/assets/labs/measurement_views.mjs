import {controls,output,table,note} from './controls.mjs';

export function mountMeasurement(stage) {
  controls(stage,[
    {name:'completedSteps',label:'Completed steps N in measured RUN(N)',value:40,min:1},
    {name:'runSeconds',label:'Measured RUN(N) duration, seconds',value:10,min:0,step:'any'},
    {name:'loadToReadySeconds',label:'Load to READY duration, seconds',value:2.5,min:0,step:'any'},
    {name:'finishSeconds',label:'FINISH duration, seconds',value:0.05,min:0,step:'any'},
  ],configuration=>{
    const host=output(stage);host.replaceChildren();
    const {completedSteps,runSeconds,loadToReadySeconds,finishSeconds}=configuration;
    if(!Number.isSafeInteger(completedSteps)||completedSteps<1||!Number.isFinite(runSeconds)||runSeconds<=0||![loadToReadySeconds,finishSeconds].every(value=>Number.isFinite(value)&&value>=0))throw new Error('Require whole N >= 1, positive RUN(N) duration, and finite nonnegative load and FINISH durations');
    const perStep=runSeconds/completedSteps;
    table(host,['Synthetic completed-work session calculation','Seconds'],[
      ['Scored time per completed step (elapsed / N)',perStep],
      ['Measured RUN(N) duration (scored)',runSeconds],
      ['Load to READY duration (outside the score and the scored-time limit)',loadToReadySeconds],
      ['FINISH duration (outside score; training reports finish-growth value)',finishSeconds],
    ]);
    note(host,'Every number above is a user input or its arithmetic consequence, never an engine timing. This illustrates MEAS-001 completed-work session scoring (ordinary_train_session_completed_work_v1 and ordinary_forward_session_completed_work_v1): elapsed_ns / N over the warmed RUN(N) window while reporting load_to_ready and FINISH separately. Training sessions report a finish-growth value alongside the point and measure steady-step main and GPU memory during RUN(N); forward sessions report no finish-growth value and collect memory in a separate untimed run. Three fresh scored starts with three measured intervals each, descriptive spread, external memory peaks, and correctness checks are not supplied by this toy.');
  });
}
