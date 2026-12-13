// This worker only loads the engine. It receives no picture, settings or training data.
try {
  const response = await fetch(new URL("./engine.wasm", import.meta.url), {redirect:"error",credentials:"omit"});
  if (!response.ok) throw Error("The browser engine could not be loaded.");
  const bytes = await response.arrayBuffer();
  postMessage({bytes}, [bytes]);
} catch (error) { postMessage({message:error.message}); }
close();
