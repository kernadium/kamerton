// The film story's recorded teaching run, registered by the page's "nn" data script at build time.
const data = window.KAMERTON.data.nn;
if (!data) throw new Error('the teaching run data is not bundled with this page');
export default data;
