var html = "";
var equalAxes = false;
var colorVariable = 'Total_Volume';
var sizeVariable = 'GTVn_Volume';
var dimentionalityReductionVariable = 'TSNE';
// Customize the number of ticks you want to display (e.g., 3)
var numberOfTicks = 2;
var Backuphtml = "";
function visScatter2d(filedataFull,isData) {
  globalData = filedataFull;
  d3.select(".legend-container").remove();
  colorVariable = document.getElementById("dropdownColorOption").value;
  sizeVariable = document.getElementById("dropdownSizeOption").value;
dimentionalityReductionVariable = document.getElementById("dropdownDimensionalityReductionOption").value;
  //console.log("colorVariable: " + colorVariable);
  d3.select("g").remove();
  d3.select("svg").remove();
  var checkbox = document.querySelector("#brush");

  checkbox.addEventListener("change", function () {
    if (this.checked) {
      start_brush_tool(); // Checkbox is checked..
    } else {
      end_brush_tool(); // Checkbox is not checked..
    }
  });
  var bufferValue =5.0;
  // Calculate initial zoom extent based on the min and max values of XVal and YVal
  var xExtent = d3.extent(filedataFull, function (d) {
 if(dimentionalityReductionVariable=="TSNE")
        {
            return parseFloat(d.x);
        }
        else{
          return parseFloat(d.PCA_1);
        }
 
    //return parseFloat(d.x);
  });
  xExtent[0] -= bufferValue;
  xExtent[1] += bufferValue;
  var yExtent = d3.extent(filedataFull, function (d) {
    if(dimentionalityReductionVariable=="TSNE")
        {
            return parseFloat(d.y);
        }
        else{
          return parseFloat(d.PCA_2);
        }
    
    //return parseFloat(d.y);
  });
  yExtent[0] -= bufferValue;
  yExtent[1] += bufferValue;
  //console.log("xExtent: " + xExtent);
  //console.log("yExtent: " + yExtent);
  // set the dimensions and margins of the graph
  var margin = { top: 20, right: 5, bottom: 40, left: 30 },
    plotwidth = chartWidth - margin.left - margin.right,
    plotheight = height - margin.top - margin.bottom;

  var zoom = d3
    .zoom()
    //.scaleExtent([1, 1]) // This control how much you can unzoom (x0.5) and zoom (x20)
    //.translateExtent([[-1000, 1000], [height + 100, width + 100]])
    .on("zoom", zoomed);

  // append the SVG object to the body of the page
  SVG = d3
    .select("#dataviz_axisZoom")
    .append("svg")
    .attr("width", plotwidth + margin.left + margin.right)
    .attr("height", plotheight + margin.top + margin.bottom)
    .call(zoom)
    .append("g")
    .attr("transform", "translate(" + margin.left + "," + margin.top + ")");
    var x;
    var y;
    if(equalAxes)
    {
      var scale = d3.scaleLinear().domain([Math.min(xExtent[0], yExtent[0]), Math.max(xExtent[1], yExtent[1])]).range([0, Math.min(plotwidth, plotheight)]);

       x = scale;
       y = scale;
    }
    else{
       x = d3.scaleLinear().domain(xExtent).range([0, plotwidth]);
       y = d3.scaleLinear().domain(yExtent).range([plotheight, 0]);
    }

    

    var newX = x;
    var newY = y;

  var brush = d3
      .brush()
      .extent([
        [0, 0],
        [plotwidth, plotheight],
      ])
      .on("end", brushended),
    idleTimeout,
    idleDelay = 350;
    var xAxis ;
    var yAxis;
    if(equalAxes)
    {
       xAxis = SVG.append("g")
  .attr("class", "x axis")
  .attr("id", "axis--x")
  .attr("transform", "translate(0," + plotheight + ")")
  .call(d3.axisBottom(x));

 yAxis = SVG.append("g")
  .attr("class", "y axis")
  .attr("id", "axis--y")
  .call(d3.axisLeft(y));
    }
    else{
  // Add X axis
   xAxis = SVG.append("g")
    .attr("class", "x axis")
    .attr("id", "axis--x")
    .attr("transform", "translate(0," + plotheight + ")")
    .call(d3.axisBottom(x));

  // Add Y axis
   yAxis = SVG.append("g")
    .attr("class", "y axis")
    .attr("id", "axis--y")
    .call(d3.axisLeft(y));
    }


  // Add a clipPath: everything out of this area won't be drawn.
  var clip = SVG.append("defs")
    .append("SVG:clipPath")
    .attr("id", "clip")
    .append("SVG:rect")
    .attr("width", plotwidth)
    .attr("height", plotheight)
    .attr("x", 0)
    .attr("y", 0);

  // Create the scatter variable: where both the circles and the brush take place
  var scatter = SVG.append("g").attr("clip-path", "url(#clip)");

  function updateChart(newX, newY) {
    var t = SVG.transition().duration(750);

    // update axes with these new boundaries
    xAxis.transition(t).call(d3.axisBottom(newX));
    yAxis.transition(t).call(d3.axisLeft(newY));

    // update circle position
    scatter
      .selectAll("circle")
      .transition(t)
      .attr("cx", function (d) {
        if(dimentionalityReductionVariable=="TSNE")
        {
            return newX(d.XVal);
        }
        else{
          return newX(d.PCA_1);
        }
        

      })
      .attr("cy", function (d) {
        if(dimentionalityReductionVariable=="TSNE")
        {
            return newY(d.YVal);
        }
        else{
          return newY(d.PCA_2);
        }

      });
  }

  // now the user can zoom and it will trigger the function called updateChart
  // A function that updates the chart when the user zoom and thus new boundaries are available
  function zoomed() {
    // recover the new scale
    newX = d3.event.transform.rescaleX(x);
    newY = d3.event.transform.rescaleY(y);

    // update axes with these new boundaries
    xAxis.call(d3.axisBottom(newX));
    yAxis.call(d3.axisLeft(newY));

    // update circle position
    scatter
      .selectAll("circle")
      .attr("cx", function (d) {
        if(dimentionalityReductionVariable=="TSNE")
        {
            return newX(d.XVal);
        } 
        else{
          return newX(d.PCA_1);
        }

      })
      .attr("cy", function (d) {
        if(dimentionalityReductionVariable=="TSNE")
        {
            return newY(d.YVal);
        }
        else{
          return newY(d.PCA_2);
        }

      });
  }

  function idled() {
    idleTimeout = null;
  }

  function brushended() {
    var s = d3.event.selection;

    if (!s) {
      if (!idleTimeout) return (idleTimeout = setTimeout(idled, idleDelay));
      newX = x.domain(x0);
      newY = y.domain(y0);
    } else {
      newX = x.domain([s[0][0], s[1][0]].map(newX.invert));
      newY = y.domain([s[1][1], s[0][1]].map(newY.invert));

      SVG.select(".brush").call(brush.move, null);
    }
    updateChart(newX, newY);
  }

  function start_brush_tool() {
    SVG.append("g").attr("class", "brush").call(brush);
  }

  function end_brush_tool() {
    SVG.selectAll("g.brush").remove();
  }

  var tooltip = d3
    .select("body")
    .append("div")
    .attr("class", "tooltip")
    .style("opacity", 0)
    .style("position", "absolute")
    .style("bottom", "15px")
    .style("right", "15px");
  var clickedPoint = null;
  // tooltip mouseover event handler
  var tipMouseclick = function (d) {
    clickedPoint = d; // Store the clicked point
    var inputString = d.Patient;
    var parts = inputString.split("-");

    var result = parts[0] + "-" + parts[1].toString().padStart(3, "0");
    var fileF = "/_data/hecktor2022/processed-croppedv3-1_5/labels/" + result + "__v3.nii.gz";
    //var fileF=d.path;
    selectColormap("Black");
    selectVolume(fileF);
    html = "";
html =
  "XVal: " +
  "<b>" +
  d.XVal +
  "</b>" +
  "<br/>" +
  "YVal: " +
  "<b>" +
  d.YVal +
  "</b>" +
  "<br/>" +
  "Patient: " +
  "<b>" +
  d.Patient +
  "</b>" +
  "<br/>" +
  "Iter: " +
  "<b>" +
  d.Iter +
  "</b>" +
  "<br/>" +
  "Image Shape: " +
  "<b>" +
  d.Image_Shape +
  "</b>" +
  "<br/>" +
  "Image Spacing: " +
  "<b>" +
  d.Image_Spacing +
  "</b>" +
  "<br/>" +
  "Brain Threshold SUV: " +
  "<b>" +
  d["Brain_Threshold_SUV"] +
  "</b>" +
  "<br/>" +
  "Mean SUV: " +
  "<b>" +
  d.Mean_SUV +
  "</b>" +
  "<br/>" +
  "Volume_Info: " +
  "<b>" +
  d.Volume_Info +
  "</b>" +
  "<br/>" +
  "GTVp Volume: " +
  "<b>" +
  d.GTVp_Volume +
  "</b>" +
  "<br/>" +
  "GTVn Volume: " +
  "<b>" +
  d.GTVn_Volume +
  "</b>" +
  "<br/>" +
  "Total Volume: " +
  "<b>" +
  d.Total_Volume +
  "</b>" +
  "<br/>" +
  "Hospital: " +
  "<b>" +
  d.Hospital +
  "</b>" +
  "<br/>";
    Backuphtml = html;
    tooltip.html(html).transition().duration(200).style("opacity", 0.9);
  };
  var tipMouseover = function (d) {
    //var color = colorScale(d.manufacturer);
    html = "";
    html =
    "XVal: " +
    "<b>" +
    d.XVal +
    "</b>" +
    "<br/>" +
    "YVal: " +
    "<b>" +
    d.YVal +
    "</b>" +
    "<br/>" +
    "Patient: " +
    "<b>" +
    d.Patient +
    "</b>" +
    "<br/>" +
    "Iter: " +
    "<b>" +
    d.Iter +
    "</b>" +
    "<br/>" +
    "Image Shape: " +
    "<b>" +
    d.Image_Shape +
    "</b>" +
    "<br/>" +
    "Image Spacing: " +
    "<b>" +
    d.Image_Spacing +
    "</b>" +
    "<br/>" +
    "Brain Threshold SUV: " +
    "<b>" +
    d["Brain_Threshold_SUV"] +
    "</b>" +
    "<br/>" +
    "Mean SUV: " +
    "<b>" +
    d.Mean_SUV +
    "</b>" +
    "<br/>" +
    "Volume_Info: " +
    "<b>" +
    d.Volume_Info +
    "</b>" +
    "<br/>" +
    "GTVp Volume: " +
    "<b>" +
    d.GTVp_Volume +
    "</b>" +
    "<br/>" +
    "GTVn Volume: " +
    "<b>" +
    d.GTVn_Volume +
    "</b>" +
    "<br/>" +
    "Total Volume: " +
    "<b>" +
    d.Total_Volume +
    "</b>" +
    "<br/>" +
    "Hospital: " +
    "<b>" +
    d.Hospital +
    "</b>" +
    "<br/>";

    tooltip.html(html).transition().duration(200).style("opacity", 0.9);
    // Reset button click event listener
    d3.select("#resetButton").on("click", function () {
      // Reset clicked status and outline styles for all circles
      scatter.selectAll("circle").each(function (circleData) {
        circleData.clicked = false;
        d3.select(this)
          .style("stroke", "#000") // Reset outline color to default
          .style("stroke-width", 1); // Reset outline width to default
      });

      // Reset clickedPoint
      clickedPoint = null;

      // Hide the tooltip
      tooltip.transition().duration(300).style("opacity", 0);
    });
  };
  // tooltip mouseout event handler
  var tipMouseout = function (d) {
    html = "";
    tooltip.html(Backuphtml).transition().duration(200).style("opacity", 0.9);
  };

  function reset_zoom() {
    newX = x.domain(x0);
    newY = y.domain(y0);

    updateChart(newX, newY);
  }

 data = filedataFull;
  //console.log(fileNameFull);
  //d3.csv(fileNameFull, function (data) {
    // Add circles
    // Extract data from the "data" array
    /*      const inputData = data.map((item) => {
        const values = Array.from({ length: 50 }, (_, i) =>
          parseFloat(item[i])
        );
        return values;
      });*/

    // tSNE initialization
    //var opt = { epsilon: 10 };
    //var tsne = new tsnejs.tSNE(opt);

    // Initialize data for tSNE with pairwise dissimilarities
    //tsne.initDataRaw(inputData);

    // Run tSNE for 500 iterations
    /*for (var k = 0; k < 500; k++) {
        tsne.step();
      }*/
    //format data ointo finalXala with new XVal and YVal
var finalData = data.map((item, index) => {

let ShapeObj = item.Tumor_Volumes|| {};
let CTShapeObj = JSON.parse(ShapeObj);
let GTVp_Volume = CTShapeObj['1'] || 0;
let GTVn_Volume = 0 + CTShapeObj['2'] || 0+CTShapeObj['3'] || 0+CTShapeObj['4'] || 0+CTShapeObj['5'] || 0;
let Total_Volume = GTVp_Volume + GTVn_Volume;
  return {
    XVal: parseFloat(item.x),
    YVal: parseFloat(item.y),
    Patient: item.Patient,
    Iter: item.Iter,
    Image_Shape: item.Image_Shape,
    Image_Spacing: item.Image_Spacing,
    Brain_Threshold_SUV: item["Brain_Threshold_(SUV)"],
    Volume_Info : item.Tumor_Volumes,
    Mean_SUV: item.Mean_SUV,
    path: item.path,
    GTVp_Volume: GTVp_Volume,
    GTVn_Volume: GTVn_Volume,
    Total_Volume: Total_Volume,
    Hospital: item.Hospital,
    KMEANS: item.KMEANS,
    PCA_1: parseFloat(item.PCA_1),
    PCA_2: parseFloat(item.PCA_2),
  };
});
    //console.log("data: " + JSON.stringify(data));
    // Extract 2-dimensional points from tSNE result
    //var Y = tsne.getSolution();
    /*
      // Format the result into the "finalData" structure
      var finalData = data.map((item, index) => {
        return {
          XVal: parseFloat(Y[index][0].toFixed(2)),
          YVal: parseFloat(Y[index][1].toFixed(2)),
          Patient: item.Patient,
          Iter: item.Iter,
          Labels: item.Labels,
          "Voxel Counts": item["Voxel Counts"],
          CT_Shape: item.CT_Shape,
          CT_Spacing: item.CT_Spacing,
          PT_Shape: item.PT_Shape,
          PT_Spacing: item.PT_Spacing,
          GTVp_Volume: item.GTVp_Volume,
          GTVn_Volume: item.GTVn_Volume,
          Total_Volume: item.Total_Volume,
          Hospital: item.Hospital,
        };
      });
      var cleanedData = finalData.filter(
        (d) => d && typeof d.XVal === "number" && typeof d.YVal === "number"
      );
*/
    // Calculate the min and max from the XVal and YVal properties
    /* var minX = d3.min(finalData, (d) => d.XVal);
    var maxX = d3.max(finalData, (d) => d.XVal);
    var minY = d3.min(finalData, (d) => d.YVal);
    var maxY = d3.max(finalData, (d) => d.YVal);*/
    //iterate through finalData and find unique .hospital values
    //var domainData;
    //domainData = [...new Set(data.map((d) => d.Hospital))];
    //let colors = d3.schemeCategory10;
    //let colorScale = d3.scaleOrdinal().domain(domainData).range(colors);
/*
    let maxValueGTVp = d3.max(finalData, (d) => parseFloat(d.GTVp_Volume));
    let minValueGTVp = d3.min(finalData, (d) => parseFloat(d.GTVp_Volume));
    let maxValueGTVn = d3.max(finalData, (d) => parseFloat(d.GTVn_Volume));
    let minValueGTVn = d3.min(finalData, (d) => parseFloat(d.GTVn_Volume));
    //
    let maxSummation = d3.max(finalData, (d) =>
      parseFloat(d.GTVp_Volume + d.GTVn_Volume)
    );
    let minSummation = d3.min(finalData, (d) =>
      parseFloat(d.GTVp_Volume + d.GTVn_Volume)
    );
*/
// Calculate the domain and range based on the chosen variable
//let maxValueColor = d3.max(finalData, (d) => parseFloat(d[colorVariable]));
///let minValueColor = d3.min(finalData, (d) => parseFloat(d[colorVariable]));

function getColorScale(variable, data) {
  if (typeof data[0][variable] === 'number') {
    // Numerical variable
    let minValue = d3.min(data, (d) => parseFloat(d[variable]));
    let maxValue = d3.max(data, (d) => parseFloat(d[variable]));
    return d3.scaleLinear().domain([minValue, maxValue]).range(["white", "blue"]);
  } else {
    // Categorical variable
    var categoryValues = [...new Set(data.map(d => d[variable]))];

    // Remove empty strings, undefined, and trim values
    let uniqueCategories = categoryValues
      .filter(category => category && typeof category === 'string' && category.trim() !== "");

    //console.log("original categoryValues: " + JSON.stringify(categoryValues));
    //console.log("filtered uniqueCategories: " + JSON.stringify(uniqueCategories));

    return d3.scaleOrdinal().domain(uniqueCategories).range(d3.schemeCategory10);
  }
}
// Create the color scale based on the type of data
let colorScale = getColorScale(colorVariable, finalData);

// Function to determine the appropriate size scale based on the type of data
function getSizeScale(variable, data) {
  if (typeof data[0][variable] === 'number') {
    // Numerical variable
    let minValue = d3.min(data, (d) => parseFloat(d[variable]));
    let maxValue = d3.max(data, (d) => parseFloat(d[variable]));
    return d3.scaleSqrt().domain([minValue, maxValue]).range([1, 20]);
  } else {
    // Categorical variable
    var uniqueCategories = [...new Set(data.map(d => d[variable]))];
    // Filter out empty strings
    uniqueCategories = uniqueCategories.filter(category => category !== "");
    return d3.scaleSqrt().domain([0, uniqueCategories.length]).range([1, 20]);
  }
}

// Create the size scale based on the type of data
let sizeScale = getSizeScale(sizeVariable, finalData);

// Update the circle size using the chosen variable
scatter
  .selectAll("circle")
  .data(finalData)
  .enter()
  .append("circle")
  .attr("cx", function (d) {
    if(dimentionalityReductionVariable=="TSNE")
    {
        return x(d.XVal);
    }
    else{
      return x(d.PCA_1);
    }

  })
  .attr("cy", function (d) {
    if(dimentionalityReductionVariable=="TSNE")
    {
        return y(d.YVal);
    }
    else{
      return y(d.PCA_2);
    }

  })
  .attr("r", (d) => sizeScale(d[sizeVariable]))
  .attr("fill", function (d) {
    return colorScale(d[colorVariable]);
  })
      .style("opacity", 0.5)
      .style("cursor", "pointer")
      .style("stroke", function (d, i) {
        // Initially highlight the outline of the first point
        return i === 0 ? "#ff0000" : "#000";
      })
      .style("stroke-width", function (d, i) {
        // Initially set the outline width of the first point
        return i === 0 ? 2 : 1;
      })
      .each(function (d, i) {
        // Initially set the 'clicked' property for the first point
        d.clicked = i === 0;
      })
      .on("mouseover", tipMouseover)
      .on("click", function (d) {
        // Reset clicked status and outline styles for all circles
        scatter.selectAll("circle").each(function (circleData) {
          circleData.clicked = false;
          d3.select(this)
            .style("stroke", "#000") // Reset outline color to default
            .style("stroke-width", 1); // Reset outline width to default
        });

        // Toggle the 'clicked' property for the current circle
        d.clicked = !d.clicked;

        // Update the outline based on the 'clicked' status
        d3.select(this)
          .style("stroke", d.clicked ? "#ff0000" : "#000") // Red outline if clicked, else default color
          .style("stroke-width", d.clicked ? 2 : 1); // Increase outline width if clicked, else default width

        // Call the click handler function
        tipMouseclick(d);
      })
      .on("mouseout", tipMouseout);
    // Programmatically trigger a click event on the first circle
    //circles.nodes()[10].click();
    // Create legend as a div outside the SVG
    var legendContainer = "";
    legendContainer = d3
      .select("body")
      .append("div")
      .attr("class", "legend-container")
      .style("position", "absolute")
      .style("top", margin.top + "px")
      .style("right", "20px"); // Adjust right position as needed

    // Add legend items
    /*var legendItems = legendContainer
        .selectAll(".legend")
        .data(domainData)
        .enter()
        .append("div")
        .attr("class", "legend");
        */

    /*     legendItems
        .append("div")
        .style("background-color", function (d) {
          return colorScale(d);
        })
        .style("width", "18px")
        .style("height", "18px")
        .style("display", "inline-block");

      legendItems.append("span").text(function (d) {
        return d;
      });*/

    // Add color legend with ticks
var colorLegend = legendContainer
  .append("div")
  .attr("class", "legend")
  .style("margin-bottom", "10px");

colorLegend.append("span").text(colorVariable);

// Filter out any undefined or empty categories from the color scale domain
var colorScaleDomain = colorScale.domain().filter(category => category !== undefined && category !== "");

// Add color legend ticks based on the filtered domain
var colorTicks = colorLegend
  .selectAll(".tick")
  .data(colorScaleDomain)
  .enter()
  .append("div")
  .attr("class", "tick")
  .style("width", "18px")
  .style("height", "18px")
  .style("border", "1px solid black")
  .style("background-color", (d) => colorScale(d))
  .style("display", "flex")
  .style("padding", "5px")
  .style("margin", "5px");

colorTicks
  .append("span")
  .style("margin-left", "30px")
  .text((d) => d);

// Add size legend with ticks based on the chosen variable
var sizeLegend = legendContainer.append("div").attr("class", "legend");

sizeLegend.append("span").text(sizeVariable);

// Add size legend ticks based on the chosen variable
var sizeLegendTicks = sizeLegend
  .append("div")
  .attr("class", "legend-ticks");

// Customize the ticks as needed
var sizeTicks = sizeLegendTicks
  .selectAll(".tick")
  .data(sizeScale.ticks(10).filter((d, i) => i % Math.ceil(5 / numberOfTicks) === 0)) // Adjust the number of ticks as needed
  .enter()
  .append("div")
  .attr("class", "tick")
  .style("width", (d) => sizeScale(d) + "px")
  .style("height", (d) => sizeScale(d) + "px")
  .style("border-radius", "50%")
  .style("background-color", "transparent")
  .style("border", "1px solid #000")
  .style("display", "flex")
  .style("padding", "5px")
  .style("margin", "5px");

// Add text to size legend ticks with padding-left
sizeTicks
  .append("span")
  .style("margin-left", "30px") // Adjust the margin as needed
  .text((d) => d.toFixed(2));
 // });
}
if (firstRun) {
 /* function hasRequiredColumns(data) {
    // Define the required columns
    var requiredColumns = ['Iter','Patient','Labels','Voxel Counts','CT_Shape','CT_Spacing','PT_Shape','PT_Spacing','GTVp_Volume','GTVn_Volume','Total_Volume','Hospital','X','Y']; // replace with your column names; // Replace with your actual column names

    // Check if all required columns are present in the CSV
    return requiredColumns.every(column => data[0].hasOwnProperty(column));
  }*/
  var filePath = "/_data/hecktor2022/processed-croppedv3-1_5/meta/latent_segment150.csv";
  var filename = filePath.substring(filePath.lastIndexOf('/') + 1);
  //var filename = filePath.split('/').pop();
  // Create an XMLHttpRequest object to load the file
  var xhr = new XMLHttpRequest();
  xhr.open("GET", filePath, true);

  xhr.onload = function () {
    if (xhr.status === 200) {
      // Parse the CSV data using PapaParse
      Papa.parse(xhr.responseText, {
        header: true, // Treat the first row as header
        dynamicTyping: true,
        complete: function (results) {
          // Check if the required columns are present
          if (hasRequiredColumns(results.data)) {
            // Update the span text with the name of the uploaded file
            var fileNameSpan = document.getElementById('file-name');
            fileNameSpan.textContent = "Current selected file: " + filename;
            //remove the last empty line if present

// Get the last object in the results.data array
// Get the last object in the results.data array
var lastLine = results.data[results.data.length - 1];

// Check if the last line is empty or contains only null values
if (Object.keys(lastLine).length === 0 || (Object.keys(lastLine).every(key => lastLine[key] === null))) {
    // If it is, remove it from the array
    results.data.pop();
}
            //console.log("File path:", filePath);
            visScatter2d(results.data, 1);
          } else {
            alert("CSV columns do not match the required columns.");
          }
        }
      });
    } else {
      alert("Failed to load file. Status code: " + xhr.status);
    }
  };

  xhr.send();
  // Function to populate dropdowns
  function populateDropdown(dropdownId, preselectedOption,dataOptions) {
    var dropdown = document.getElementById(dropdownId);

    for (var i = 0; i < dataOptions.length; i++) {
      var option = document.createElement("option");
      option.value = dataOptions[i];
      option.text = dataOptions[i];
      
      // Set the selected attribute for the preselected option
      if (dataOptions[i] === preselectedOption) {
        option.selected = true;
      }

      dropdown.add(option);
    }
  }
  var optionValues = [
"GTVp_Volume",
    "GTVn_Volume", "Total_Volume", "Hospital","KMEANS"
  ]; 

  populateDropdown("dropdownColorOption","KMEANS",optionValues);
  // Remove the last element
  optionValues.pop();
  optionValues.pop();
  populateDropdown("dropdownSizeOption","Total_Volume",optionValues);




  firstRun = false;
}
