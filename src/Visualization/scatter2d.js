var html = "";
var Backuphtml = "";
function visScatter2d(filedataFull,isData) {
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

  
  // set the dimensions and margins of the graph
  var margin = { top: 10, right: 30, bottom: 30, left: 60 },
    plotwidth = chartWidth - margin.left - margin.right,
    plotheight = height - margin.top - margin.bottom;

  var zoom = d3
    .zoom()
    //.scaleExtent([1, 1]) // This control how much you can unzoom (x0.5) and zoom (x20)
    //.translateExtent([[-100, -100], [height + 100, width + 100]])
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

  var x0 = [4, 8];
  var y0 = [0, 9];

  var x = d3.scaleLinear().domain(x0).range([0, plotwidth]);

  var y = d3.scaleLinear().domain(y0).range([plotheight, 0]);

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

  // Add X axis
  var xAxis = SVG.append("g")
    .attr("class", "x axis")
    .attr("id", "axis--x")
    .attr("transform", "translate(0," + plotheight + ")")
    .call(d3.axisBottom(x));

  // Add Y axis
  var yAxis = SVG.append("g")
    .attr("class", "y axis")
    .attr("id", "axis--y")
    .call(d3.axisLeft(y));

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
        return newX(d.XVal);
      })
      .attr("cy", function (d) {
        return newY(d.YVal);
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
        return newX(d.XVal);
      })
      .attr("cy", function (d) {
        return newY(d.YVal);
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
    var fileF = "/dataFiles/images/" + result + "_Cropped_Label.nii.gz";
    selectColormap("Black");
    selectVolume(fileF);
    html = "";
    html =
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
      "Labels: " +
      "<b>" +
      d.Labels +
      "</b>" +
      "<br/>" +
      "Voxel Counts: " +
      "<b>" +
      d["Voxel Counts"] +
      "</b>" +
      "<br/>" +
      "CT Shape: " +
      "<b>" +
      d.CT_Shape +
      "</b>" +
      "<br/>" +
      "CT Spacing: " +
      "<b>" +
      d.CT_Spacing +
      "</b>" +
      "<br/>" +
      "PT Shape: " +
      "<b>" +
      d.PT_Shape +
      "</b>" +
      "<br/>" +
      "PT Spacing: " +
      "<b>" +
      d.PT_Spacing +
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
      "Labels: " +
      "<b>" +
      d.Labels +
      "</b>" +
      "<br/>" +
      "Voxel Counts: " +
      "<b>" +
      d["Voxel Counts"] +
      "</b>" +
      "<br/>" +
      "CT Shape: " +
      "<b>" +
      d.CT_Shape +
      "</b>" +
      "<br/>" +
      "CT Spacing: " +
      "<b>" +
      d.CT_Spacing +
      "</b>" +
      "<br/>" +
      "PT Shape: " +
      "<b>" +
      d.PT_Shape +
      "</b>" +
      "<br/>" +
      "PT Spacing: " +
      "<b>" +
      d.PT_Spacing +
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
 /*
  var fileNameFull = "";
  if (document.getElementById("datasetselection").value == "pretrainedpet") {
    fileNameFull = "/dataFiles/meta/" + valueName;
  } else if (
    document.getElementById("datasetselection").value ==
    "pretrainedpetTSNEFullDataset"
  ) {
    fileNameFull = "/dataFiles/meta/" + valueName;
  } else if (
    document.getElementById("datasetselection").value == "pretrainedpetPCA"
  ) {
    fileNameFull = "/dataFiles/meta/" + valueName;
  } else if (
    document.getElementById("datasetselection").value ==
    "TSNEper030-avgpool__preTrTrue"
  ) {
    fileNameFull = "/dataFiles/meta/" + valueName;
  } else if (
    document.getElementById("datasetselection").value ==
    "PCA-avgpool__preTrTrue"
  ) {
    fileNameFull = "/dataFiles/meta/" + valueName;
  } else {
    fileNameFull =
      "/dataFiles/meta/tsne_" +
      valueName +
      "_embeddings_" +
      perplexityVal +
      ".csv";
  } */
data = filedataFull;
  //console.log(filePathFull, "filePathFull");
  //d3.csv(filedataFull, function (data) {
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
      return {
        XVal: parseFloat(item.X),
        YVal: parseFloat(item.Y),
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
    let colorScale = d3
      .scaleLinear()
      .domain([minValueGTVn, maxValueGTVn])
      .range(["white", "blue"]);
    // Define a size scale
    let sizeScale = d3
      .scaleSqrt()
      .domain([minSummation, maxSummation])
      .range([1, 20]);
    scatter
      .selectAll("circle")
      .data(finalData)
      .enter()
      .append("circle")
      .attr("cx", function (d) {
        return x(d.XVal);
      })
      .attr("cy", function (d) {
        return y(d.YVal);
      })
      .attr("r", (d) => sizeScale(d.GTVp_Volume + d.GTVn_Volume))
      //.style("fill", "#61a3a9")
      .attr("fill", function (d) {
        return colorScale(d.GTVn_Volume);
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
      .style("right", "10px"); // Adjust right position as needed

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
    // Add color legend with ticks
    var colorLegend = legendContainer
      .append("div")
      .attr("class", "legend")
      .style("margin-bottom", "10px");

    colorLegend.append("span").text("GTVn Volume");

    // Add color legend ticks
    var colorLegendTicks = colorLegend
      .append("div")
      .attr("class", "legend-ticks");

    // Customize the ticks as needed
    var colorTicks = colorLegendTicks
      .selectAll(".tick")
      .data(colorScale.ticks(5)) // Adjust the number of ticks as needed
      .enter()
      .append("div")
      .attr("class", "tick")
      .style("width", "18px")
      .style("height", "18px")
      .style("border", "1px solid black") // Add border property instead of stroke
      .style("background-color", (d) => colorScale(d))
      .style("display", "flex")
      .style("padding", "5px")
      .style("margin", "5px");

    // Add text to color legend ticks
    colorTicks
      .append("span")
      .style("margin-left", "30px")
      .text((d) => d.toFixed(2));

    // Add size legend with ticks
    var sizeLegend = legendContainer.append("div").attr("class", "legend");

    sizeLegend.append("span").text("GTVp+GTVn Volume");

    // Add size legend ticks
    var sizeLegendTicks = sizeLegend
      .append("div")
      .attr("class", "legend-ticks");

    // Customize the ticks as needed
    var sizeTicks = sizeLegendTicks
      .selectAll(".tick")
      .data(sizeScale.ticks(5)) // Adjust the number of ticks as needed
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
  //});
}
if (firstRun) {
  var filePath = "datafiles/meta/analytics_cropped__hecktor2022__withPCA__preTrTrue.csv";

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
            fileNameSpan.textContent = "Current selected file: " + filePath;

            console.log("File path:", filePath);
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

  firstRun = false;
}

